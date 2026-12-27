from __future__ import annotations

import os
import pickle
import sys
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import torch

from env_ssl_wrapper import (
    AutoBatchedWrapper,
    DoneTrackerWrapper,
    MultiprocessingVecEnv,
    StandardizeEnvWrapper,
    StandardizeWrapper,
    TensorWrapper,
    action_dim_of,
    action_space_is_discrete,
    obs_dim_of,
    reset_env,
    reset_env_at,
    write_slot_obs,
)
from env_ssl_wrapper.helpers import (
    env_action_space,
    env_autoreset_mode,
    env_autoresets,
    env_num_envs,
    get_attr,
    instantiate_env,
    is_vectorized,
    normalize_reset_out,
    safe_close,
)
from env_ssl_wrapper.latent_action.helpers import _SubEnvList, _step_at_env, can_step_at
from env_ssl_wrapper.utils import parse_wrapper

from torch_population.store import default, exists, is_sequence

# seeding (deterministic splitmix64 for CRN across slots, episodes, and generations)

_MASK64 = (1 << 64) - 1

def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & _MASK64
    return (z ^ (z >> 31)) & _MASK64

def mix_seed(*parts: int) -> int:
    x = 0
    for part in parts:
        x = (x ^ (int(part) + 0x9E3779B97F4A7C15 + (x << 6) + (x >> 2))) & _MASK64
    return _splitmix64(x) & 0x7FFFFFFF

# helpers

class _GymSpecFactory:
    def __init__(self, spec_id: str, spec_kwargs: dict):
        self.spec_id = spec_id
        self.spec_kwargs = dict(spec_kwargs)

    def __call__(self):
        import gymnasium as gym
        return gym.make(self.spec_id, **self.spec_kwargs)

def _is_picklable(obj) -> bool:
    try:
        pickle.dumps(obj)
        return True
    except Exception:
        return False

def _is_spawn_safe() -> bool:
    main_file = getattr(sys.modules.get('__main__'), '__file__', None)
    return bool(main_file and os.path.isfile(main_file))

def _is_env_instance(obj) -> bool:
    return not isinstance(obj, (type, str)) and callable(get_attr(obj, 'step')) and callable(get_attr(obj, 'reset'))

def _has_wrapper(env, cls) -> bool:
    cur = env
    while exists(cur):
        if isinstance(cur, cls):
            return True
        cur = getattr(cur, 'env', None)
    return False

def _detect_env_device(env) -> torch.device:
    cur = env
    while exists(cur):
        dev = get_attr(cur, 'device')
        if exists(dev):
            try:
                return torch.device(dev)
            except Exception:
                pass
        cur = getattr(cur, 'env', None)
    return torch.device('cpu')

def _wrap_standardized(env, device: torch.device | str | None, wrapper_kwargs: dict):
    target_device = torch.device(device) if exists(device) else _detect_env_device(env)

    # preserve pre-wrapped StandardizeEnvWrapper / TensorWrapper stacks unless extra wrapper_kwargs were requested

    if not wrapper_kwargs and _has_wrapper(env, StandardizeWrapper) and _has_wrapper(env, TensorWrapper):
        if not is_vectorized(env) and not _has_wrapper(env, AutoBatchedWrapper):
            env = AutoBatchedWrapper(env)
        if not _has_wrapper(env, DoneTrackerWrapper) and (env_num_envs(env) <= 1 or not env_autoresets(env)):
            env = DoneTrackerWrapper(env)
        return env

    if _has_wrapper(env, StandardizeWrapper):
        extras = []
        if exists(val := wrapper_kwargs.get('image_size')):
            extras.append(('image', dict(image_size = val)))
        if val := wrapper_kwargs.get('action_transform'):
            extras.append(('action_transform', dict(auto = True) if val is True else val))
        if exists(val := wrapper_kwargs.get('max_timesteps')):
            extras.append(('time_limit', dict(max_timesteps = val)))
        if not is_vectorized(env) and not _has_wrapper(env, AutoBatchedWrapper):
            extras.append('auto_batch')
        if not _has_wrapper(env, TensorWrapper):
            extras.append(('tensor', dict(device = target_device)))
        if wrapper_kwargs.get('done_tracker', True) and not _has_wrapper(env, DoneTrackerWrapper):
            extras.append('done_tracker')
        if exists(val := wrapper_kwargs.get('lambdas')):
            extras.append(('memory_trace', dict(lambdas = val, keys = wrapper_kwargs.get('keys'))))
        if exists(val := wrapper_kwargs.get('chunk_len')):
            extras.append(('action_chunk', dict(
                chunk_len = val,
                gamma = wrapper_kwargs.get('chunk_gamma', 1.),
                reward_mode = wrapper_kwargs.get('chunk_reward_mode', 'sum'),
                trace_steps = wrapper_kwargs.get('chunk_trace', False),
            )))
        if wrapper_kwargs.get('flatten_obs'):
            extras.append('flatten_obs')
        if val := wrapper_kwargs.get('normalize_state'):
            ns_kw = val if isinstance(val, dict) else (dict(keys = val) if isinstance(val, (str, tuple, list, set)) else {})
            extras.append(('state_norm', ns_kw))
        if exists(val := wrapper_kwargs.get('reset_configs')):
            extras.append(('sgs', dict(reset_configs = val, **(wrapper_kwargs.get('sgs_kwargs') or {}))))

        for item in extras:
            fn, cls = parse_wrapper(item)
            if not _has_wrapper(env, cls):
                env = fn(env)
        return env

    kw = dict(wrapper_kwargs)
    kw.setdefault('device', target_device)
    if is_vectorized(env) and env_autoresets(env):
        kw.setdefault('done_tracker', False)
    return StandardizeEnvWrapper(env, **kw)

def _reset_env_with_seeds(env, seeds: int | Sequence[int | None] | None):
    if not exists(seeds):
        return normalize_reset_out(env.reset())

    if isinstance(seeds, (int, np.integer)):
        return reset_env(env, seed = int(seeds))

    seed_list = [int(s) if exists(s) else None for s in seeds]
    if len(seed_list) == 1 or len(set(seed_list)) == 1:
        return reset_env(env, seed = seed_list[0])

    # distinct per-slot seeds (e.g. parallel episodes ep_idx=0,1,2,3 across slots)

    try:
        return normalize_reset_out(env.reset(seed = seed_list))
    except Exception:
        pass

    # fallback: seed with first slot, then per-slot reset_at where supported

    obs, info = reset_env(env, seed = seed_list[0])
    if env_num_envs(env) > 1:
        for i, s in enumerate(seed_list):
            if not exists(s):
                continue
            out = reset_env_at(env, i, seed = s)
            if not exists(out):
                break
            obs = write_slot_obs(obs, out[0], i)
    return obs, info

def _make_vector_env(
    env_spec,
    num_envs: int,
    *,
    vec: Literal['auto', 'mp', 'sync'] = 'auto',
    seed: int = 0,
):
    assert num_envs >= 1, f'num_envs must be >= 1, got {num_envs}'
    if vec not in ('auto', 'mp', 'sync'):
        raise ValueError(f"vec must be 'auto', 'mp', or 'sync', got {vec!r}")

    if num_envs == 1:
        return instantiate_env(env_spec), True

    if _is_env_instance(env_spec):
        if env_num_envs(env_spec) > 1:
            return env_spec, False
        spec = get_attr(env_spec, 'spec')
        spec_id = getattr(spec, 'id', None)
        if not exists(spec_id):
            raise ValueError(
                'num_envs > 1 requires an env id string, class, or factory callable — '
                'an arbitrary single env instance cannot be cloned'
            )
        factory = _GymSpecFactory(spec_id, getattr(spec, 'kwargs', None) or {})
    elif isinstance(env_spec, str) or callable(env_spec):
        factory = env_spec
    else:
        raise TypeError(f'cannot vectorize environment of type {type(env_spec).__name__}')

    use_mp = (vec == 'mp') or (vec == 'auto' and _is_picklable(factory) and _is_spawn_safe())
    if use_mp:
        return MultiprocessingVecEnv(factory, num_envs = num_envs, seed = seed), True

    return _SubEnvList([instantiate_env(factory) for _ in range(num_envs)]), True

def _normalize_pool_items(
    envs,
    *,
    num_envs: int | None,
    vec: Literal['auto', 'mp', 'sync'],
    seed: int,
) -> tuple[list, list[bool]]:
    if not exists(envs):
        raise ValueError('EnvPool requires an environment, factory, sequence, or mapping')

    if isinstance(envs, EnvPool):
        if envs.is_suite:
            raise ValueError('cannot flatten a suite EnvPool into a single slot pool')
        return list(envs.envs), [False] * len(envs.envs)

    if isinstance(envs, (str, type)) or _is_env_instance(envs) or (callable(envs) and not is_sequence(envs)):
        if exists(num_envs) and num_envs > 1:
            vec_env, owned = _make_vector_env(envs, num_envs, vec = vec, seed = seed)
            return [vec_env], [owned]
        if _is_env_instance(envs):
            return [envs], [False]
        return [instantiate_env(envs)], [True]

    if is_sequence(envs):
        items = list(envs)
        if not items:
            raise ValueError('EnvPool requires at least one environment')

        resolved, owned_flags = [], []
        for item in items:
            if isinstance(item, EnvPool):
                if item.is_suite:
                    raise ValueError('cannot pool a suite EnvPool inside a list')
                resolved.extend(item.envs)
                owned_flags.extend([False] * len(item.envs))
            elif _is_env_instance(item):
                resolved.append(item)
                owned_flags.append(False)
            else:
                resolved.append(instantiate_env(item))
                owned_flags.append(True)

        # pack raw single envs into one _SubEnvList so they share step_at + reset_at support

        if len(resolved) > 1 and all(not is_vectorized(e) and not _has_wrapper(e, StandardizeWrapper) for e in resolved):
            return [_SubEnvList(resolved)], [any(owned_flags)]

        return resolved, owned_flags

    raise TypeError(f'unsupported environment specification of type {type(envs).__name__}')

# reusable torch-native pool (or named multi-task suite) of env slots built on env-ssl-wrapper

class EnvPool:
    def __init__(
        self,
        envs,
        *,
        num_envs: int | None = None,
        device: torch.device | str | None = None,
        vec: Literal['auto', 'mp', 'sync'] = 'auto',
        mode: Literal['auto', 'pool', 'suite'] = 'auto',
        seed: int = 0,
        **wrapper_kwargs,
    ):
        if mode not in ('auto', 'pool', 'suite'):
            raise ValueError(f"mode must be 'auto', 'pool', or 'suite', got {mode!r}")

        self.seed = seed
        self._explicit_device = torch.device(device) if exists(device) else None
        self._wrapper_kwargs = dict(wrapper_kwargs)
        self.suites: dict[str, EnvPool] | None = None

        is_suite = (mode == 'suite') or (mode == 'auto' and isinstance(envs, Mapping))

        if is_suite:
            if isinstance(envs, Mapping):
                named_items = list(envs.items())
            elif is_sequence(envs):
                named_items = [(str(i), e) for i, e in enumerate(envs)]
            else:
                named_items = [('env', envs)]

            if not named_items:
                raise ValueError('EnvPool suite requires at least one environment')

            self.suites = {
                str(name): (
                    sub if isinstance(sub, EnvPool) else EnvPool(
                        sub,
                        num_envs = num_envs,
                        device = device,
                        vec = vec,
                        mode = 'pool',
                        seed = mix_seed(seed, idx),
                        **wrapper_kwargs,
                    )
                )
                for idx, (name, sub) in enumerate(named_items)
            }
            self._suite_owned = {str(name): not isinstance(sub, EnvPool) for name, sub in named_items}
            self.envs: list = []
            self._owned: list[bool] = []
            self.env_slot_counts: list[int] = []
            self.env_slot_offsets: list[int] = []
            self.slot_to_env: list[int] = []
            self.num_envs: int = sum(s.num_envs for s in self.suites.values())
            self._autoresets: list[bool] = []
            self._is_next_step: list[bool] = []
            self._can_step_at: list[bool] = []

            first_suite = next(iter(self.suites.values()))
            self.device = first_suite.device
            self.action_space = first_suite.action_space
            self.is_discrete = first_suite.is_discrete
            self.action_dim = first_suite.action_dim
            self.obs_dim = first_suite.obs_dim
        else:
            raw_envs, owned = _normalize_pool_items(envs, num_envs = num_envs, vec = vec, seed = seed)
            self.envs = [_wrap_standardized(e, device = device, wrapper_kwargs = wrapper_kwargs) for e in raw_envs]
            self._owned = owned
            self._suite_owned = {}

            self.env_slot_counts = [int(env_num_envs(e)) for e in self.envs]
            self.env_slot_offsets = []
            self.slot_to_env = []
            offset = 0
            for idx, count in enumerate(self.env_slot_counts):
                self.env_slot_offsets.append(offset)
                self.slot_to_env.extend([idx] * count)
                offset += count

            self.num_envs = offset
            self._autoresets = [bool(env_autoresets(e)) for e in self.envs]
            self._is_next_step = [env_autoreset_mode(e) == 'NEXT_STEP' for e in self.envs]
            self._can_step_at = [bool(can_step_at(e)) for e in self.envs]

            first = self.envs[0]
            self.device = default(self._explicit_device, _detect_env_device(first))
            self.action_space = env_action_space(first)
            self.is_discrete = bool(action_space_is_discrete(self.action_space))
            self.action_dim = action_dim_of(first)
            self.obs_dim = obs_dim_of(first)

        # persistent state for continuous fixed-step RL rollouts

        self._obs: list | None = None
        self._infos: list | None = None
        self._hidden = None
        self._ep_returns: torch.Tensor | None = None
        self._ep_lengths: torch.Tensor | None = None
        self._ep_steps: torch.Tensor | None = None
        self._ep_discounts: torch.Tensor | None = None
        self._ep_success: torch.Tensor | None = None
        self._step_slots_done: np.ndarray | None = None
        self._next_step_pending: np.ndarray | None = None
        self._closed: bool = False

    @property
    def is_suite(self) -> bool:
        return exists(self.suites)

    @property
    def env_names(self) -> tuple[str, ...]:
        return tuple(self.suites.keys()) if self.is_suite else ('env',)

    @property
    def has_state(self) -> bool:
        return exists(self._obs)

    def clear_rollout_state(self):
        self._obs = self._infos = self._hidden = None
        self._ep_returns = self._ep_lengths = self._ep_steps = self._ep_discounts = self._ep_success = None
        self._step_slots_done = self._next_step_pending = None
        if self.is_suite:
            for sub in self.suites.values():
                sub.clear_rollout_state()

    def reset(self, seed: int | Sequence[int | None] | None = None):
        if self.is_suite:
            return {
                name: sub.reset(seed = mix_seed(seed, idx) if isinstance(seed, (int, np.integer)) else seed)
                for idx, (name, sub) in enumerate(self.suites.items())
            }

        self.clear_rollout_state()
        obs_list, info_list = [], []
        for idx, env in enumerate(self.envs):
            n = self.env_slot_counts[idx]
            if isinstance(seed, (int, np.integer)):
                sub_seed = mix_seed(int(seed), idx, 0)
            elif is_sequence(seed):
                off = self.env_slot_offsets[idx]
                sub_seed = seed[off : off + n]
            else:
                sub_seed = None
            obs, info = _reset_env_with_seeds(env, sub_seed)
            obs_list.append(obs)
            info_list.append(info)

        self._obs = obs_list
        self._infos = info_list
        self._ep_returns = torch.zeros(self.num_envs, dtype = torch.float32, device = self.device)
        self._ep_lengths = torch.zeros(self.num_envs, dtype = torch.long, device = self.device)
        self._ep_steps = torch.zeros(self.num_envs, dtype = torch.long, device = self.device)
        self._ep_discounts = torch.ones(self.num_envs, dtype = torch.float32, device = self.device)
        self._ep_success = torch.zeros(self.num_envs, dtype = torch.bool, device = self.device)
        self._step_slots_done = np.zeros(self.num_envs, dtype = bool)
        self._next_step_pending = np.zeros(self.num_envs, dtype = bool)
        return (obs_list[0], info_list[0]) if len(obs_list) == 1 else (obs_list, info_list)

    def step_sub_env(self, env_idx: int, actions, local_indices: Sequence[int] | None = None):
        env = self.envs[env_idx]
        if exists(local_indices) and len(local_indices) < self.env_slot_counts[env_idx] and self._can_step_at[env_idx]:
            return _step_at_env(env, list(local_indices), actions), True
        return env.step(actions), False

    def reset_sub_env_slot(self, env_idx: int, local_slot: int, seed: int | None = None):
        env = self.envs[env_idx]
        if self.env_slot_counts[env_idx] == 1:
            return reset_env(env, seed = seed)
        return reset_env_at(env, local_slot, seed = seed)

    def rollout(self, population, **kwargs):
        from torch_population.rollout import rollout
        return rollout(population, self, **kwargs)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.is_suite:
            for name, sub in self.suites.items():
                if self._suite_owned.get(name, False):
                    sub.close()
            return
        for env, owned in zip(self.envs, self._owned, strict = True):
            if owned:
                safe_close(env)

    def __enter__(self) -> EnvPool:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __repr__(self) -> str:
        if self.is_suite:
            names = ', '.join(f'{k}:{v.num_envs}' for k, v in self.suites.items())
            return f'EnvPool(suite=[{names}], device={self.device})'
        return f'EnvPool(num_envs={self.num_envs}, device={self.device})'
