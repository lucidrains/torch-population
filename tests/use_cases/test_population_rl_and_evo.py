from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from torch_population import EnvPool, Population


class ContextualBanditControlEnv(gym.Env):
    """Fast 4-step control env: optimal action matches sign(obs[0])."""

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-2., 2., shape = (2,), dtype = np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.rng = np.random.default_rng(0)
        self.state = np.zeros(2, dtype = np.float32)
        self.t = 0

    def reset(self, *, seed = None, options = None):
        super().reset(seed = seed)
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.t = 0
        self.state = self.rng.uniform(-1., 1., size = (2,)).astype(np.float32)
        return self.state.copy(), {}

    def step(self, action):
        target = 1 if self.state[0] >= 0.0 else 0
        reward = 1.0 if int(action) == target else -1.0
        self.t += 1
        self.state = self.rng.uniform(-1., 1., size = (2,)).astype(np.float32)
        return self.state.copy(), reward, self.t >= 4, False, {'success': reward > 0}


def test_neuroevolution_ga_with_envpool():
    torch.manual_seed(0)
    P, elites = 12, 3
    net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    pop = Population(net, pop_size = P)

    with EnvPool(ContextualBanditControlEnv, num_envs = 12, vec = 'sync') as pool:
        init_fit = pop.rollout(pool, episodes = 4, seed = 0, deterministic = True, store = False).fitness.max().item()

        for gen in range(15):
            res = pop.rollout(pool, episodes = 4, seed = gen, deterministic = True, store = False)
            fit = res.fitness
            winners = fit.topk(elites).indices
            losers = fit.topk(P - elites, largest = False).indices
            parents = winners[torch.randint(elites, (len(losers),))]
            with torch.no_grad():
                pop.flat_params[losers] = pop.flat_params[parents] + 0.15 * torch.randn_like(pop.flat_params[losers])

        final_fit = pop.rollout(pool, episodes = 4, seed = 0, deterministic = True, store = False).fitness.max().item()
        assert final_fit > init_fit + 1.5


def test_hybrid_evo_plus_elite_experience_distillation():
    """Roll out population -> select top-k elite experience -> distill into a student via dataloader."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2))
    pop = Population(net, pop_size = 16)

    with EnvPool(ContextualBanditControlEnv, num_envs = 8, vec = 'sync') as pool:
        res = pop.rollout(pool, episodes = 4, seed = 7, deterministic = True)
        elite_ids = res.fitness.topk(4).indices
        elite_exp = res.select(elite_ids)

        student = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2))
        opt = torch.optim.AdamW(student.parameters(), lr = 2e-2)

        with torch.no_grad():
            loss_before = F.cross_entropy(student(elite_exp.obs), elite_exp.actions).item()

        for _ in range(10):
            for batch in elite_exp.dataloader(batch_size = 32, shuffle = True):
                opt.zero_grad()
                F.cross_entropy(student(batch.obs), batch.actions).backward()
                opt.step()

        with torch.no_grad():
            loss_after = F.cross_entropy(student(elite_exp.obs), elite_exp.actions).item()

        assert loss_after < loss_before * 0.5


def test_on_policy_population_actor_critic_with_grid():
    """Fixed-step (P, B, T) grid collection + vectorized colocated PopulationOptimizer update."""
    torch.manual_seed(0)

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
        def forward(self, obs):
            return self.net(obs)

    pop = Population(Policy(), pop_size = 4)
    opt = pop.optimizer(torch.optim.Adam, lr = 5e-2)

    with EnvPool(ContextualBanditControlEnv, num_envs = 8, vec = 'sync') as pool:
        init_eval = pop.rollout(pool, episodes = 8, seed = 100, deterministic = True, store = False).fitness.mean().item()

        for _ in range(25):
            res = pop.rollout(pool, steps = 16)
            grid = res.grid()  # (P=4, B=2, T=16, ...)
            assert grid.obs.shape == (4, 2, 16, 2)

            # vectorized policy gradient update across all P members simultaneously
            obs_flat = grid.obs.reshape(4, -1, 2)
            act_flat = grid.actions.reshape(4, -1)
            rew_flat = grid.rewards.reshape(4, -1)
            adv = (rew_flat - rew_flat.mean(dim = -1, keepdim = True)) / (rew_flat.std(dim = -1, keepdim = True) + 1e-6)

            logits = pop(obs_flat, per_individual = True)  # (4, 32, 2)
            log_probs = Categorical(logits = logits).log_prob(act_flat)
            loss = -(log_probs * adv).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

        final_eval = pop.rollout(pool, episodes = 8, seed = 100, deterministic = True, store = False).fitness.mean().item()
        assert final_eval > init_eval + 1.5
