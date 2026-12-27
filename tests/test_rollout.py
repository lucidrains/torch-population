from __future__ import annotations

import os
import socket
import torch.multiprocessing as mp
import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributions import Categorical

from env_ssl_wrapper import (
    AutoresetVectorMockEnv,
    DMControlMockEnv,
    IsaacMockEnv,
    PufferVectorMockEnv,
    StandardizeEnvWrapper,
)
from torch_population import EnvPool, Population, TransitionBatch

# deterministic test envs (top-level for multiprocessing spawn pickling)

class CounterEnv(gym.Env):
    """Deterministic env where state[0] increments 0->1->...->horizon and state[1] encodes seed."""

    def __init__(self, horizon: int = 5, reward_scale: float = 1.0):
        super().__init__()
        self.horizon = horizon
        self.reward_scale = reward_scale
        self.observation_space = gym.spaces.Box(-1e4, 1e4, shape = (2,), dtype = np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.t = 0
        self.ep_seed = 0
        self.closed = False

    def reset(self, *, seed = None, options = None):
        super().reset(seed = seed)
        self.t = 0
        if seed is not None:
            self.ep_seed = int(seed) % 10000
        return np.array([float(self.t), float(self.ep_seed)], dtype = np.float32), {}

    def step(self, action):
        self.t += 1
        a = int(action)
        obs = np.array([float(self.t), float(self.ep_seed)], dtype = np.float32)
        term = self.t >= self.horizon
        reward = self.reward_scale * (1.0 + 0.5 * a)
        return obs, reward, term, False, {'success': bool(term and a == 1)}

    def close(self):
        self.closed = True


class VariableLengthEnv(gym.Env):
    """Episode length depends on action and seed, exercising work-stealing and padding."""

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-100., 100., shape = (3,), dtype = np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.t = 0
        self.limit = 4
        self.seed_val = 0.0

    def reset(self, *, seed = None, options = None):
        super().reset(seed = seed)
        self.t = 0
        s = int(seed) if seed is not None else 0
        self.seed_val = float(s % 100) / 100.0
        self.limit = 3 + (s % 5)
        return np.array([0.0, self.seed_val, float(self.limit)], dtype = np.float32), {}

    def step(self, action):
        self.t += 1
        a = int(action)
        if a == 1 and self.t == 2:
            self.limit = min(self.limit + 3, 10)
        obs = np.array([float(self.t), self.seed_val, float(self.limit)], dtype = np.float32)
        term = self.t >= self.limit
        return obs, 1.0 + 2.0 * a, term, False, {'success': bool(term and self.limit >= 6)}


class RigidNextStepVecEnv:
    """Mimics Gymnasium 1.x CartPoleVectorEnv: NEXT_STEP autoreset with NO per-slot reset_at."""

    num_envs = 4
    is_vector = True
    autoreset_mode = gym.vector.AutoresetMode.NEXT_STEP
    observation_space = gym.spaces.Box(-100., 100., shape = (2,), dtype = np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, horizons = (3, 5, 4, 6)):
        self.horizons = np.array(horizons, dtype = int)
        self.t = np.zeros(4, dtype = int)
        self.prev_done = np.zeros(4, dtype = bool)

    def reset(self, seed = None, options = None):
        self.t = np.zeros(4, dtype = int)
        self.prev_done = np.zeros(4, dtype = bool)
        return np.stack([self.t.astype(np.float32), np.arange(4, dtype = np.float32)], axis = -1), {}

    def step(self, actions):
        self.t += 1
        term = self.t >= self.horizons
        trunc = np.zeros(4, dtype = bool)
        rew = np.ones(4, dtype = np.float32)
        self.t[self.prev_done] = 0
        rew[self.prev_done] = 0.0
        term[self.prev_done] = False
        self.prev_done = term | trunc
        obs = np.stack([self.t.astype(np.float32), np.arange(4, dtype = np.float32)], axis = -1)
        return obs, rew, term, trunc, {}


class NonAutoresetVecEnv:
    """Vector env with autoresets=False and no reset_at (must latch done & group-reset)."""

    num_envs = 4
    is_vector = True
    autoresets = False
    observation_space = gym.spaces.Box(-100., 100., shape = (2,), dtype = np.float32)
    action_space = gym.spaces.Box(-1., 1., shape = (2,), dtype = np.float32)

    def __init__(self, horizons = (3, 4, 5, 6)):
        self.horizons = np.array(horizons, dtype = int)
        self.t = np.zeros(4, dtype = int)

    def reset(self, seed = None):
        self.t = np.zeros(4, dtype = int)
        return np.stack([self.t.astype(np.float32), np.arange(4, dtype = np.float32)], axis = -1), {}

    def step(self, actions):
        self.t += 1
        term = self.t >= self.horizons
        trunc = np.zeros(4, dtype = bool)
        rew = np.ones(4, dtype = np.float32)
        obs = np.stack([self.t.astype(np.float32), np.arange(4, dtype = np.float32)], axis = -1)
        return obs, rew, term, trunc, {}


class FastTorchNativeVecEnv:
    is_vector = True
    autoresets = True
    torch_native = True

    def __init__(self, num_envs = 8, obs_dim = 4, act_dim = 2, horizon = 6):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.device = torch.device('cpu')
        self.observation_space = gym.spaces.Box(-10., 10., (obs_dim,), dtype = np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (act_dim,), dtype = np.float32)
        self.obs = torch.zeros(num_envs, obs_dim)
        self.t = torch.zeros(num_envs, dtype = torch.long)

    def reset(self, seed = None):
        g = torch.Generator().manual_seed(int(seed or 0))
        self.obs = torch.randn(self.num_envs, self.obs_dim, generator = g)
        self.t.zero_()
        return self.obs.clone(), {}

    def step(self, action):
        assert torch.is_tensor(action), 'torch_native env should receive torch actions directly'
        self.t += 1
        self.obs = self.obs + 0.1 * action.mean(dim = -1, keepdim = True)
        rew = -self.obs.pow(2).mean(dim = -1)
        term = self.t >= self.horizon
        trunc = torch.zeros_like(term)
        info = {}
        if term.any():
            info['final_observation'] = self.obs.clone()
            info['_final_observation'] = term.clone()
            self.obs[term] = 0.0
            self.t[term] = 0
        return self.obs.clone(), rew, term, trunc, info


def _mlp(in_dim, out_dim, hidden = 16, seed = 0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))


# 1. Noop, populated, subsets, and PopulationView parity

def test_noop_populated_and_subset_parity():
    net = _mlp(2, 2, seed = 1)
    noop = Population(net)
    pop1 = Population(net, pop_size = 1)
    pop4 = Population(net, pop_size = 4, keep_first = True)

    r_noop = noop.rollout(CounterEnv(5), episodes = 2, seed = 7, deterministic = True)
    r_pop1 = pop1.rollout(CounterEnv(5), episodes = 2, seed = 7, deterministic = True)
    r_pop4 = pop4.rollout(CounterEnv(5), episodes = 2, seed = 7, deterministic = True)
    r_sub = pop4.rollout(CounterEnv(5), members = [0, 2], episodes = 2, seed = 7, deterministic = True)
    r_view = pop4.view(0).rollout(CounterEnv(5), episodes = 2, seed = 7, deterministic = True)

    assert r_noop.fitness.shape == (1,)
    assert r_pop1.fitness.shape == (1,)
    assert r_pop4.fitness.shape == (4,)
    assert r_sub.fitness.shape == (2,)
    assert r_sub.members == (0, 2)
    assert set(r_sub.member_ids.tolist()) == {0, 2}

    assert torch.allclose(r_noop.fitness, r_pop1.fitness)
    assert torch.allclose(r_noop.fitness[0], r_pop4.fitness[0])
    assert torch.allclose(r_view.fitness[0], r_pop4.fitness[0])
    assert torch.allclose(r_sub.fitness, r_pop4.fitness[[0, 2]])
    assert torch.allclose(r_noop.obs, r_pop1.obs)


# 2. Exact next_obs (final_observation) & zero phantom transitions across env kinds

@pytest.mark.parametrize('kind', [
    'single',
    'sync_vec',
    'gym_sync_next_step',
    'gym_sync_same_step',
    'rigid_next_step',
])
def test_exact_transitions_and_final_observation(kind):
    pop = Population(_mlp(2, 2, seed = 3), pop_size = 3)

    if kind == 'single':
        env, kw = CounterEnv(5), {}
    elif kind == 'sync_vec':
        env, kw = (lambda: CounterEnv(5)), dict(num_envs = 4, vec = 'sync')
    elif kind == 'gym_sync_next_step':
        env, kw = gym.vector.SyncVectorEnv([lambda: CounterEnv(5) for _ in range(4)]), {}
    elif kind == 'gym_sync_same_step':
        env, kw = gym.vector.SyncVectorEnv([lambda: CounterEnv(5) for _ in range(4)], autoreset_mode = gym.vector.AutoresetMode.SAME_STEP), {}
    elif kind == 'rigid_next_step':
        env, kw = RigidNextStepVecEnv((3, 5, 4, 6)), {}

    try:
        r_ep = pop.rollout(env, episodes = 2, seed = 11, deterministic = True, **kw)
        assert r_ep.num_episodes == 6
        diff = r_ep.next_obs[:, 0] - r_ep.obs[:, 0]
        assert torch.allclose(diff, torch.ones_like(diff)), f'{kind}: bad next_obs diff {diff.unique().tolist()}'
        if kind != 'rigid_next_step':
            assert (r_ep.next_obs[r_ep.terminated, 0] == 5.0).all()
            assert r_ep.episode_success is not None
            assert r_ep.episode_success.shape == (6,)

        r_st = pop.rollout(env, steps = 12, seed = 11, deterministic = True, **kw)
        grid = r_st.grid()
        if kind != 'rigid_next_step':
            diff_st = r_st.next_obs[:, 0] - r_st.obs[:, 0]
            assert torch.allclose(diff_st, torch.ones_like(diff_st))
            assert grid.mask.all()
        else:
            # rigid NEXT_STEP marks dummy reset steps False in grid.mask while keeping real steps exact
            valid = grid.mask.reshape(-1)
            assert not valid.all()
            real_diff = r_st.next_obs[valid, 0] - r_st.obs[valid, 0]
            assert torch.allclose(real_diff, torch.ones_like(real_diff))
    finally:
        if hasattr(env, 'close'):
            env.close()


# 3. CRN seeding & work-stealing parity across E=1, E<P, E==P, E>P (even/uneven), and MP

def test_crn_and_work_stealing_invariance():
    pop = Population(_mlp(3, 2, seed = 5), pop_size = 6)

    r_single = pop.rollout(VariableLengthEnv, episodes = 3, seed = 99, deterministic = True)
    r_under = pop.rollout(VariableLengthEnv, num_envs = 4, vec = 'sync', episodes = 3, seed = 99, deterministic = True)
    r_equal = pop.rollout(VariableLengthEnv, num_envs = 6, vec = 'sync', episodes = 3, seed = 99, deterministic = True)
    r_uneven = pop.rollout(VariableLengthEnv, num_envs = 10, vec = 'sync', episodes = 3, seed = 99, deterministic = True)
    r_double = pop.rollout(VariableLengthEnv, num_envs = 12, vec = 'sync', episodes = 3, seed = 99, deterministic = True)

    for other in (r_under, r_equal, r_uneven, r_double):
        assert torch.allclose(r_single.fitness, other.fitness)
        assert torch.equal(r_single.episode_lengths, other.episode_lengths)
        assert len(r_single) == len(other)

    # verify parallel slots for one member got 2 DISTINCT episode seeds, identical across all members
    pop2 = Population(_mlp(2, 2, seed = 5), pop_size = 6)
    r_par = pop2.rollout(CounterEnv, num_envs = 12, vec = 'sync', episodes = 2, seed = 77, deterministic = True)
    eps = r_par.episodes()
    by_m = {}
    for ep in eps:
        by_m.setdefault(ep.member_id, []).append(float(ep.obs[0, 1].item()))
    ref_seeds = by_m[0]
    assert len(set(ref_seeds)) == 2, 'parallel episodes for the same member must have distinct seeds'
    for m in range(6):
        assert by_m[m] == ref_seeds, 'all members must share the exact same CRN episode seed sequence'


def test_multiprocessing_vec_env_crn_parity():
    pop = Population(_mlp(2, 2, seed = 2), pop_size = 4)
    r_sync = pop.rollout(CounterEnv, num_envs = 2, vec = 'sync', episodes = 2, seed = 13, deterministic = True)
    r_mp = pop.rollout(CounterEnv, num_envs = 2, vec = 'mp', episodes = 2, seed = 13, deterministic = True)
    assert torch.allclose(r_sync.fitness, r_mp.fitness)
    assert torch.allclose(r_sync.obs, r_mp.obs)


# 4. Grouped (K, B) vmap vs sequential loop equivalence + torch_native env

def test_vmap_vs_loop_equivalence_and_torch_native():
    net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2), nn.Tanh())
    pop = Population(net, pop_size = 4)

    for num_envs in (2, 4, 6, 8):
        env1 = FastTorchNativeVecEnv(num_envs = num_envs)
        env2 = FastTorchNativeVecEnv(num_envs = num_envs)
        r_vmap = pop.rollout(env1, steps = 10, seed = 0, vmap = True)
        r_loop = pop.rollout(env2, steps = 10, seed = 0, vmap = False)
        assert torch.allclose(r_vmap.fitness, r_loop.fitness, atol = 1e-5)
        assert torch.allclose(r_vmap.actions, r_loop.actions, atol = 1e-5)


# 5. Persistent EnvPool continuation across fixed-step chunks & ownership rules

def test_persistent_envpool_continuation_and_ownership():
    pop = Population(_mlp(2, 2, seed = 0), pop_size = 2)
    raw = CounterEnv(horizon = 7)

    with EnvPool(raw) as pool:
        s1 = pool.rollout(pop, steps = 4, seed = 0, deterministic = True)
        assert s1.num_episodes == 0
        # partial return fallback when 0 completed episodes
        assert (s1.fitness > 0).all()

    # user-owned raw env must NOT be closed by EnvPool
    assert not raw.closed

    with EnvPool(CounterEnv, num_envs = 4, vec = 'sync') as pool:
        c1 = pop.rollout(pool, steps = 4, seed = 0, deterministic = True)
        c2 = pop.rollout(pool, steps = 4, deterministic = True)
        # CounterEnv has horizon 5 -> episodes start at step 0 in c1 and finish at step 1 of c2!
        assert c1.num_episodes == 0
        assert c2.num_episodes == 4
        assert (c2.episode_lengths == 5).all()
        assert c1.grid().obs.shape == (2, 2, 4, 2)
        assert torch.allclose(c2.grid().obs[:, :, 0, 0], torch.full((2, 2), 4.0))

        # explicit reset=True restarts from t=0
        c3 = pop.rollout(pool, steps = 3, reset = True, seed = 0, deterministic = True)
        assert torch.allclose(c3.grid().obs[:, :, 0, 0], torch.zeros(2, 2))


# 6. Experience views, filtering, dataloader, streaming sinks, and buffer interop

def test_experience_views_filtering_and_buffer_interop():
    pop = Population(_mlp(3, 2, seed = 8), pop_size = 4)
    step_events = []
    ep_events = []

    res = pop.rollout(
        VariableLengthEnv,
        num_envs = 4,
        vec = 'sync',
        episodes = 2,
        seed = 5,
        deterministic = True,
        on_step = step_events.append,
        on_episode = ep_events.append,
    )

    assert len(ep_events) == 8
    assert sum(len(ev['rewards']) for ev in step_events) == res.num_steps
    assert len(res) == res.num_steps

    # padded view
    pad = res.padded()
    assert pad.rewards.shape[0] == 8
    assert pad.mask.sum().item() == len(res)
    assert torch.equal(pad.lengths, res.episode_lengths)

    # episodes view
    eps = res.episodes()
    assert len(eps) == 8
    assert sum(len(e) for e in eps) == len(res)

    # select / __getitem__ / by_member
    elites = res.fitness.topk(2).indices
    sub = res.select(elites)
    assert sub.fitness.shape == (2,)
    assert set(sub.member_ids.tolist()) == set(elites.tolist())
    m0 = res[0]
    assert m0.members == (0,)
    assert (m0.member_ids == 0).all()
    by_m = res.by_member()
    assert len(by_m) == 4 and sum(len(v) for v in by_m.values()) == len(res)

    # sample & dataloader
    batch = res.sample(16)
    assert isinstance(batch, TransitionBatch) and len(batch) == 16
    total_seen = sum(len(b) for b in res.dataloader(batch_size = 11, shuffle = True))
    assert total_seen == len(res)

    # store=False keeps fitness & fires callbacks without holding transitions
    ep_cb_no_store = []
    res_nostore = pop.rollout(
        VariableLengthEnv, num_envs = 4, vec = 'sync', episodes = 2, seed = 5,
        deterministic = True, store = False, on_episode = ep_cb_no_store.append,
    )
    assert not res_nostore.has_experience
    assert len(res_nostore) == 0
    assert torch.allclose(res_nostore.fitness, res.fitness)
    assert len(ep_cb_no_store) == 8
    assert ep_cb_no_store[0].obs is None  # released after callback

    # to_buffer with memmap-replay-buffer style store_episode()
    class FakeReplayBuffer:
        fieldnames = ('state', 'action', 'reward', 'done')
        meta_fieldnames = ('member_id',)
        def __init__(self):
            self.stored = []
        def store_episode(self, **kwargs):
            self.stored.append(kwargs)

    buf = FakeReplayBuffer()
    written = res.to_buffer(buf)
    assert written == 8
    assert all(set(ep_d.keys()) == {'state', 'action', 'reward', 'done', 'member_id'} for ep_d in buf.stored)


# 7. Deep config: act extras, custom fn, RNN hidden (GRU + LSTM), ES params, vmap=False, no_grad=False

def test_actor_critic_extras_custom_fn_and_differentiable():
    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(2, 16), nn.SiLU())
            self.actor = nn.Linear(16, 2)
            self.critic = nn.Linear(16, 1)

        def act_and_value(self, obs):
            h = self.trunk(obs)
            return self.actor(h), self.critic(h).squeeze(-1)

    pop = Population(ActorCritic(), pop_size = 4)

    def sample_ac(out):
        logits, value = out
        dist = Categorical(logits = logits)
        a = dist.sample()
        return a, {'log_prob': dist.log_prob(a), 'value': value}

    res = pop.rollout(
        CounterEnv, num_envs = 8, vec = 'sync', steps = 6,
        fn = 'act_and_value', act = sample_ac, no_grad = False, seed = 0,
    )
    grid = res.grid()
    assert grid.extras['log_prob'].shape == (4, 2, 6)
    assert grid.extras['value'].shape == (4, 2, 6)
    loss = -(grid.extras['log_prob'] * grid.rewards).mean() + grid.extras['value'].pow(2).mean()
    loss.backward()
    assert pop.population_parameters._pop_param.grad is not None
    assert pop.population_parameters._pop_param.grad.abs().sum() > 0


def test_recurrent_pytree_hidden_resets_at_episode_boundary():
    class TupleRNNPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_in = nn.Linear(2, 8)
            self.w_h = nn.Linear(8, 8)
            self.head = nn.Linear(8, 2)

        def init_hidden(self, batch_size, device = 'cpu'):
            return (torch.zeros(batch_size, 8, device = device), torch.zeros(batch_size, 1, device = device))

        def forward(self, obs, state):
            h, step_count = state
            h_next = torch.tanh(self.w_in(obs) + self.w_h(h))
            c_next = step_count + 1.0
            return (self.head(h_next), c_next.squeeze(-1)), (h_next, c_next)

    pop = Population(TupleRNNPolicy(), pop_size = 2)
    res = pop.rollout(
        CounterEnv, num_envs = 2, vec = 'sync', steps = 11,
        init_hidden = True,
        act = lambda out: (out[0].argmax(-1), {'h_count': out[1]}),
        seed = 0,
    )
    # CounterEnv has horizon 5 -> hidden step counter must cycle [1,2,3,4,5, 1,2,3,4,5, 1]
    counts = res.grid().extras['h_count'][0, 0].tolist()
    assert counts == [1., 2., 3., 4., 5., 1., 2., 3., 4., 5., 1.]


def test_es_flat_params_and_non_vmap_distribution():
    net = _mlp(2, 2, seed = 4)
    single = Population(net)
    torch.manual_seed(0)
    perturbed = single.flat_params.detach() + 0.2 * torch.randn(6, single.flat_params.numel())
    res_es = single.rollout(CounterEnv, num_envs = 4, vec = 'sync', params = perturbed, episodes = 2, seed = 0, deterministic = True)
    assert res_es.fitness.shape == (6,)
    assert res_es.members == (0, 1, 2, 3, 4, 5)

    # verify matches evaluating each perturbed vector individually
    r0 = single.rollout(CounterEnv, params = perturbed[0], episodes = 2, seed = 0, deterministic = True)
    assert torch.allclose(res_es.fitness[0], r0.fitness[0])

    # Distribution-returning module via vmap=False
    class DistNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 2)
        def forward(self, obs):
            return Categorical(logits = self.lin(obs))

    pop_d = Population(DistNet(), pop_size = 3)
    res_d = pop_d.rollout(
        CounterEnv, num_envs = 3, vec = 'sync', episodes = 2, vmap = False,
        act = lambda d: (a := d.probs.argmax(-1), {'lp': d.log_prob(a)}),
        seed = 0,
    )
    assert res_d.fitness.shape == (3,)
    assert res_d.extras['lp'].shape == (len(res_d),)


def test_custom_fitness_gamma_agg_and_auto_episodes():
    pop = Population(_mlp(2, 2, seed = 9), pop_size = 2)
    r_disc = pop.rollout(CounterEnv(5), episodes = 1, gamma = 0.5, seed = 0, deterministic = True)
    r_undisc = pop.rollout(CounterEnv(5), episodes = 1, gamma = 1.0, seed = 0, deterministic = True)
    assert (r_disc.fitness < r_undisc.fitness).all()

    r_len = pop.rollout(CounterEnv(5), episodes = 1, fitness_fn = 'length', seed = 0, deterministic = True)
    assert torch.allclose(r_len.fitness, torch.full((2,), 5.0))

    r_custom = pop.rollout(
        CounterEnv(5), episodes = 2,
        fitness_fn = lambda ep: float(ep.actions.float().mean().item()),
        agg = 'max', store = False, seed = 0, deterministic = True,
    )
    assert r_custom.fitness.shape == (2,) and not r_custom.has_experience

    r_auto = pop.rollout(CounterEnv, num_envs = 6, vec = 'sync', episodes = 'auto', seed = 0)
    assert r_auto.num_episodes == 6  # max(1, 6 // 2) = 3 episodes per member * 2 members = 6


# 8. Multi-env pools, suites, mocks, and env-ssl-wrapper research wrappers

def test_multi_env_pools_suites_and_env_ssl_wrappers():
    pop = Population(_mlp(2, 2, seed = 6), pop_size = 3)

    # pool of multiple already-vectorized envs
    v1 = gym.vector.SyncVectorEnv([lambda: CounterEnv(4) for _ in range(2)])
    v2 = gym.vector.SyncVectorEnv([lambda: CounterEnv(4) for _ in range(3)])
    try:
        with EnvPool([v1, v2]) as pool:
            assert pool.num_envs == 5
            r = pop.rollout(pool, episodes = 2, seed = 0, deterministic = True)
            assert r.num_episodes == 6
    finally:
        v1.close(); v2.close()

    # named multi-task suite (dict)
    with EnvPool({'low': CounterEnv(4, reward_scale = 1.0), 'high': CounterEnv(4, reward_scale = 3.0)}) as suite:
        assert suite.is_suite
        rs = pop.rollout(suite, episodes = 2, seed = 0, deterministic = True)
        assert rs.env_names == ('low', 'high')
        assert set(rs.env_fitness.keys()) == {'low', 'high'}
        assert torch.allclose(rs.env_fitness['high'], 3.0 * rs.env_fitness['low'])
        assert torch.allclose(rs.fitness, 0.5 * (rs.env_fitness['low'] + rs.env_fitness['high']))
        assert set(rs.env_ids.tolist()) == {0, 1}

    # non-autoreset vec env
    pop_cont = Population(nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2), nn.Tanh()), pop_size = 2)
    r_na = pop_cont.rollout(NonAutoresetVecEnv(), episodes = 2, seed = 0)
    assert r_na.num_episodes == 4

    # env-ssl-wrapper mocks (Isaac dict obs, AutoresetVec, PufferVec, DMControl)
    class IsaacDictPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2), nn.Tanh())
        def forward(self, obs):
            return self.net(obs['state'])

    r_isaac = Population(IsaacDictPolicy(), pop_size = 2).rollout(IsaacMockEnv(), steps = 6)
    assert set(r_isaac.grid().obs.keys()) == {'state', 'image'}
    assert r_isaac.grid().obs['image'].shape == (2, 2, 6, 3, 8, 8)

    pop_4 = Population(nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2), nn.Tanh()), pop_size = 2)
    for mock in (AutoresetVectorMockEnv(), PufferVectorMockEnv(), DMControlMockEnv()):
        rm = pop_4.rollout(mock, episodes = 1, max_steps = 8)
        assert rm.num_episodes == 2

    # pre-wrapped StandardizeEnvWrapper (idempotent) + normalize_state + action_chunk + memory_trace
    pre = StandardizeEnvWrapper(CounterEnv(5), normalize_state = dict(update_mode = 'deferred'))
    r_pre = pop.rollout(pre, steps = 8)
    assert r_pre.grid().obs.shape == (3, 1, 8, 2)

    with EnvPool(CounterEnv, num_envs = 2, vec = 'sync', chunk_len = 2, chunk_gamma = 0.9) as pool_chunk:
        pop_chunk = Population(_mlp(2, 4, seed = 1), pop_size = 2)
        rc = pop_chunk.rollout(pool_chunk, episodes = 2, act = lambda out: out.view(-1, 2, 2).argmax(-1))
        assert (rc.episode_lengths == 5).all()

    with EnvPool(CounterEnv, num_envs = 2, vec = 'sync', lambdas = (0.9,)) as pool_mt:
        class MemTracePolicy(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Linear(4, 2)
            def forward(self, obs):
                return self.net(torch.cat((obs['obs'], obs['trace']), dim = -1))
        rmt = Population(MemTracePolicy(), pop_size = 2).rollout(pool_mt, episodes = 1)
        assert set(rmt.obs.keys()) == {'obs', 'trace'}


# 9. Distributed (gloo 2-rank shard & replicate)

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

def _dist_worker(rank: int, world_size: int, port: int, out_queue):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group('gloo', rank = rank, world_size = world_size)
    try:
        torch.manual_seed(0)
        pop = Population(_mlp(3, 2, seed = 7), pop_size = 4)
        r_shard = pop.rollout(
            VariableLengthEnv, num_envs = 2, vec = 'sync',
            episodes = 2, seed = 21, deterministic = True, distributed = 'shard',
        )
        r_rep = pop.rollout(
            VariableLengthEnv, num_envs = 2, vec = 'sync',
            episodes = 2, seed = 21, deterministic = True, distributed = 'replicate',
        )
        out_queue.put((rank, r_shard.fitness.cpu().tolist(), r_rep.fitness.cpu().tolist()))
    finally:
        dist.destroy_process_group()

def test_distributed_shard_and_replicate():
    torch.manual_seed(0)
    ref_pop = Population(_mlp(3, 2, seed = 7), pop_size = 4)
    ref_fit = ref_pop.rollout(VariableLengthEnv, num_envs = 2, vec = 'sync', episodes = 2, seed = 21, deterministic = True).fitness

    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    port = _free_port()
    mp.spawn(_dist_worker, args = (2, port, q), nprocs = 2, join = True)

    results = dict()
    for _ in range(2):
        rank, shard_fit, rep_fit = q.get(timeout = 10)
        results[rank] = (torch.tensor(shard_fit), torch.tensor(rep_fit))

    # shard matches single-process reference exactly and is identical across ranks
    assert torch.allclose(results[0][0], ref_fit)
    assert torch.allclose(results[1][0], ref_fit)
    # replicate all-reduced mean is identical across ranks
    assert torch.allclose(results[0][1], results[1][1])
