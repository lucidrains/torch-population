import math
import sys
import time
from pathlib import Path

import gymnasium as gym
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.distributions import Categorical
from torch.optim import Adam

from env_ssl_wrapper import record_actor_video
from torch_population import EnvPool, Population

# constants

POP_SIZE = 4
NUM_ENVS = 16
STEPS_PER_ROLLOUT = 512
UPDATES = 220
PPO_EPOCHS = 6
MINIBATCH_SIZE = 128
GAMMA = 0.999
GAE_LAMBDA = 0.98
CLIP_EPS = 0.2
VF_COEF = 0.5
BASE_LR = 5e-4
MIN_LR = 3e-5
TARGET_KL = 0.03
EVAL_EVERY = 30
PBT_STOP_UPDATE = 150
TARGET_SCORE = 282.
SEED = 42

# helpers

def exists(v):
    return v is not None

def ortho_linear(in_dim, out_dim, std = 2. ** 0.5):
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain = std)
    nn.init.zeros_(layer.bias)
    return layer

def mlp(in_dim, hidden, out_dim, out_std):
    return nn.Sequential(
        ortho_linear(in_dim, hidden),
        nn.ReLU(),
        ortho_linear(hidden, hidden),
        nn.ReLU(),
        ortho_linear(hidden, out_dim, std = out_std),
    )

# model (separate actor/critic MLPs so unnormalized value gradients never swamp the policy)

class ActorCritic(nn.Module):
    def __init__(self, obs_dim = 8, hidden = 128, act_dim = 4):
        super().__init__()
        self.actor = mlp(obs_dim, hidden, act_dim, out_std = 0.01)
        self.critic = mlp(obs_dim, hidden, 1, out_std = 1.)

    def forward(self, obs):
        return self.actor(obs), self.critic(obs).squeeze(-1)

# policy action adapters (run outside vmap on batched outputs)

def sample_ac(out):
    logits, value = out
    dist = Categorical(logits = logits)
    action = dist.sample()
    return action, {'log_prob': dist.log_prob(action), 'value': value}

def greedy_ac(out):
    return out[0].argmax(dim = -1)

# GAE on a (p, b, t) rollout grid with exact time-limit truncation bootstrapping

@torch.no_grad()
def compute_gae(grid, next_values):
    rewards, values = grid.rewards, grid.extras['value']
    not_term = (~grid.terminated).float()
    not_done = (~grid.dones).float()

    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[..., 0])

    for t in reversed(range(rewards.shape[-1])):
        delta = rewards[..., t] + GAMMA * next_values[..., t] * not_term[..., t] - values[..., t]
        gae = delta + GAMMA * GAE_LAMBDA * not_done[..., t] * gae
        advantages[..., t] = gae

    return advantages, advantages + values

# main

def main(record_video: str | None = None):
    torch.manual_seed(SEED)
    t0 = time.perf_counter()

    pop = Population(ActorCritic(), pop_size = POP_SIZE)
    opt = pop.optimizer(Adam, lr = BASE_LR, eps = 1e-5)  # scalar lr keeps batched Adam fast path
    base_ent = torch.tensor([0.004, 0.007, 0.010, 0.014])

    with EnvPool('LunarLander-v3', num_envs = NUM_ENVS, vec = 'sync', seed = SEED) as pool:
        for update in range(1, UPDATES + 1):
            progress = (update - 1) / max(1, UPDATES - 1)
            lr = MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1. + math.cos(math.pi * progress))
            opt.param_groups[0]['lr'] = lr
            ent_coef = base_ent * (1. - 0.95 * progress)

            # 1. vectorized population rollout

            res = pop.rollout(pool, steps = STEPS_PER_ROLLOUT, act = sample_ac)
            grid = res.grid()  # (p, b, t, ...)

            valid = res.fitness.isfinite()
            if valid.any():
                pop.ema_('fitness', res.fitness, decay = 0.6, members = valid)

            # bootstrap final values from last next_obs + any time-limit truncated states

            with torch.no_grad():
                _, last_v = pop(grid.next_obs[:, :, -1], per_individual = True)
                next_values = torch.cat([grid.extras['value'][..., 1:], rearrange(last_v, 'p b -> p b 1')], dim = -1)
                if grid.truncated.any():
                    _, trunc_v = pop(rearrange(grid.next_obs, 'p b t d -> p (b t) d'), per_individual = True)
                    next_values = torch.where(grid.truncated, trunc_v.reshape_as(next_values), next_values)

            adv, returns = compute_gae(grid, next_values)

            obs_flat = rearrange(grid.obs, 'p b t d -> p (b t) d')
            act_flat = rearrange(grid.actions, 'p b t -> p (b t)')
            old_lp = rearrange(grid.extras['log_prob'], 'p b t -> p (b t)')
            adv_flat = rearrange(adv, 'p b t -> p (b t)')
            ret_flat = rearrange(returns, 'p b t -> p (b t)')
            batch_per_member = obs_flat.shape[1]

            # 2. vectorized PPO minibatches across all P members (sum across P, mean across batch)

            pop.train()
            kl_stop = False
            for _ in range(PPO_EPOCHS):
                perm = torch.randperm(batch_per_member)
                for start in range(0, batch_per_member, MINIBATCH_SIZE):
                    idx = perm[start : start + MINIBATCH_SIZE]
                    mb_adv = adv_flat[:, idx]
                    mb_adv = (mb_adv - mb_adv.mean(dim = -1, keepdim = True)) / (mb_adv.std(dim = -1, keepdim = True) + 1e-8)

                    logits, values = pop(obs_flat[:, idx], per_individual = True)
                    dist = Categorical(logits = logits)
                    log_ratio = dist.log_prob(act_flat[:, idx]) - old_lp[:, idx]
                    ratio = log_ratio.exp()

                    pg_loss = -torch.minimum(ratio * mb_adv, ratio.clamp(1. - CLIP_EPS, 1. + CLIP_EPS) * mb_adv).mean(dim = -1)
                    vf_loss = F.mse_loss(values, ret_flat[:, idx], reduction = 'none').mean(dim = -1)
                    ent_loss = dist.entropy().mean(dim = -1)

                    opt.zero_grad()
                    (pg_loss + VF_COEF * vf_loss - ent_coef * ent_loss).sum().backward()
                    pop.clip_grad_norm_(0.5, names = 'actor.*')
                    pop.clip_grad_norm_(0.5, names = 'critic.*')
                    opt.step()

                    with torch.no_grad():
                        if ((ratio - 1.) - log_ratio).mean().item() > TARGET_KL:
                            kl_stop = True
                            break
                if kl_stop:
                    break

            ema_fit = pop.tracked('fitness')
            if update == 1 or update % 20 == 0 or update == UPDATES:
                shown = ema_fit if exists(ema_fit) else res.fitness
                total_steps = update * NUM_ENVS * STEPS_PER_ROLLOUT
                dt = time.perf_counter() - t0
                print(
                    f'update {update:3d}/{UPDATES} ({total_steps:7d} steps, {total_steps / dt:5.0f} sps, lr={lr:.1e}) | '
                    f'ema: {[round(x, 1) for x in shown.tolist()]} | best={shown.max():6.1f} | {dt:5.1f}s',
                    flush = True,
                )

            # 3. periodic deterministic CRN eval + CRN-driven PBT exploit/explore

            if update >= 60 and update % EVAL_EVERY == 0 and update < UPDATES:
                val_fit = pop.rollout(pool, episodes = 10, seed = 1000, act = greedy_ac, store = False).fitness
                print(
                    f'  [CRN val @ u={update:3d}] members: {[round(x, 1) for x in val_fit.tolist()]} | '
                    f'best={val_fit.max():.1f} | {time.perf_counter() - t0:.1f}s',
                    flush = True,
                )
                if val_fit.max().item() >= TARGET_SCORE:
                    break
                if update <= PBT_STOP_UPDATE:
                    best, worst = val_fit.argmax().item(), val_fit.argmin().item()
                    if best != worst and val_fit[best] > val_fit[worst] + 20.:
                        pop.replace(worst, best, reset_opt = False)
                        with torch.no_grad():
                            pop.flat_params[worst].add_(0.002 * torch.randn_like(pop.flat_params[worst]))
                        print(f'  -> PBT: #{worst} ({val_fit[worst]:.1f}) <- #{best} ({val_fit[best]:.1f})', flush = True)

        # final deterministic CRN eval on val (seed=1000) and unseen held-out test (seed=2000)

        val_res = pop.rollout(pool, episodes = 10, seed = 1000, act = greedy_ac, store = False)
        test_res = pop.rollout(pool, episodes = 20, seed = 2000, act = greedy_ac, store = False)
        best_idx = test_res.fitness.argmax().item()
        best_rets = test_res[best_idx].episode_returns
        best_lens = test_res[best_idx].episode_lengths.float()
        print(
            f'\nFinished in {time.perf_counter() - t0:.1f}s:\n'
            f'  CRN val  (10 eps, seed=1000): {[round(x, 1) for x in val_res.fitness.tolist()]} (best={val_res.fitness.max():.1f})\n'
            f'  CRN test (20 eps, seed=2000): {[round(x, 1) for x in test_res.fitness.tolist()]}\n'
            f'  best member #{best_idx} unseen test: {best_rets.mean():.1f} +/- {best_rets.std():.1f} '
            f'(min={best_rets.min():.1f}, max={best_rets.max():.1f}, mean_len={best_lens.mean():.0f})',
            flush = True,
        )

    if exists(record_video):
        video_path = record_actor_video(
            pop[best_idx].actor,
            lambda **kw: gym.make('LunarLander-v3', **kw),
            Path(record_video),
            episodes = 5,
            seed = 2000,
            video_select = 'best',
            save_gif = False,
        )
        print(f'Saved best unseen rollout video to {video_path}', flush = True)

if __name__ == '__main__':
    main(record_video = sys.argv[1] if len(sys.argv) > 1 else None)
