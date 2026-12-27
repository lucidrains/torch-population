from __future__ import annotations

import inspect
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, is_tensor
from torch.distributions import Bernoulli, Categorical, Distribution
from torch.utils._pytree import tree_flatten, tree_map, tree_structure, tree_unflatten

from env_ssl_wrapper import (
    maybe_get_final_observation,
    maybe_get_success,
    write_slot_obs,
)
from env_ssl_wrapper.helpers import get_attr, to_numpy

from torch_population.env import EnvPool, _reset_env_with_seeds, mix_seed
from torch_population.parameters import PopulationParameters
from torch_population.store import default, exists, is_int_index, normalize_index, reduce_pop

if TYPE_CHECKING:
    from torch_population.torch_population import Population

# pytree helpers

def _tree_to(tree, *, device: torch.device | None = None, detach: bool = False):
    def _convert(x):
        if not is_tensor(x):
            return x
        t = x.detach() if detach else x
        return t.to(device) if (exists(device) and t.device != device) else t
    return tree_map(_convert, tree)

def _tree_clone(tree):
    return tree_map(lambda x: x.clone() if is_tensor(x) else x, tree)

def _tree_index(tree, idx):
    def _take(x):
        if not is_tensor(x):
            return x
        return x[idx.to(x.device)] if is_tensor(idx) else x[idx]
    return tree_map(_take, tree)

def _tree_slice(tree, start: int, end: int):
    return tree_map(lambda x: x[start:end] if is_tensor(x) else x, tree)

def _tree_cat(trees: Sequence, dim: int = 0):
    if not trees:
        return None
    if len(trees) == 1:
        return trees[0]
    first = trees[0]
    if is_tensor(first):
        return torch.cat(list(trees), dim = dim)
    spec = tree_structure(first)
    cols = zip(*(tree_flatten(t)[0] for t in trees), strict = True)
    return tree_unflatten([torch.cat(list(col), dim = dim) if is_tensor(col[0]) else col[0] for col in cols], spec)

def _tree_stack(trees: Sequence, dim: int = 0):
    first = trees[0]
    if is_tensor(first):
        return torch.stack(list(trees), dim = dim)
    spec = tree_structure(first)
    cols = zip(*(tree_flatten(t)[0] for t in trees), strict = True)
    return tree_unflatten([torch.stack(list(col), dim = dim) if is_tensor(col[0]) else col[0] for col in cols], spec)

def _tree_reshape_lead(tree, new_lead: tuple[int, ...], old_lead_ndim: int = 1):
    return tree_map(lambda x: x.reshape(*new_lead, *x.shape[old_lead_ndim:]) if is_tensor(x) else x, tree)

def _tree_zeros_like_batch(sample, batch_size: int):
    return tree_map(
        lambda x: torch.zeros((batch_size, *x.shape[1:]), device = x.device, dtype = x.dtype) if is_tensor(x) else x,
        sample,
    )

def _tree_scatter(batch_size: int, buckets: list[tuple[list[int], Any]]):
    needs_grad = any(is_tensor(leaf) and leaf.requires_grad for _, b in buckets for leaf in tree_flatten(b)[0])

    if not needs_grad:
        out = _tree_zeros_like_batch(buckets[0][1], batch_size)
        for positions, val in buckets:
            pos_t = torch.tensor(positions, dtype = torch.long)
            def _assign(dst, src, p = pos_t):
                if is_tensor(dst):
                    dst[p.to(dst.device)] = src.to(dst.device, dst.dtype)
            tree_map(_assign, out, val)
        return out

    # differentiable reassembly via inverse index permutation

    all_pos = [p for positions, _ in buckets for p in positions]
    inv = [0] * batch_size
    for rank, pos in enumerate(all_pos):
        inv[pos] = rank
    return _tree_index(_tree_cat([val for _, val in buckets], dim = 0), torch.tensor(inv, dtype = torch.long))

def _tree_where_done(done_mask: Tensor, final_tree, next_tree):
    if not exists(final_tree):
        return next_tree

    def _select(fin, nxt):
        if not is_tensor(nxt):
            return nxt
        fin_t = fin if is_tensor(fin) else torch.as_tensor(fin, device = nxt.device, dtype = nxt.dtype)
        if fin_t.device != nxt.device or fin_t.dtype != nxt.dtype:
            fin_t = fin_t.to(device = nxt.device, dtype = nxt.dtype)
        if fin_t.shape != nxt.shape:
            return nxt
        m = done_mask.to(device = nxt.device, dtype = torch.bool)
        if m.ndim < nxt.ndim:
            m = m.reshape(*m.shape, *((1,) * (nxt.ndim - m.ndim)))
        return torch.where(m, fin_t, nxt)

    try:
        return tree_map(_select, final_tree, next_tree)
    except Exception:
        return next_tree

def _tree_update_slots(tree, indices: Sequence[int], values):
    idx_t = torch.tensor(list(indices), dtype = torch.long)

    def _upd(dst, src):
        if not is_tensor(dst):
            return dst
        out = dst.clone()
        out[idx_t.to(out.device)] = src.to(out.device, out.dtype)
        return out

    return tree_map(_upd, tree, values)

def _tree_reset_slots(tree, done_slots_t: Tensor, template):
    def _reset(d, s):
        if not is_tensor(d):
            return d
        mask = torch.zeros(d.shape[0], dtype = torch.bool, device = d.device)
        mask[done_slots_t.to(d.device)] = True
        if mask.ndim < d.ndim:
            mask = mask.reshape(*mask.shape, *((1,) * (d.ndim - mask.ndim)))
        src = s.to(device = d.device, dtype = d.dtype).unsqueeze(0).expand_as(d)
        return torch.where(mask, src, d)

    return tree_map(_reset, tree, template)

def _tree_pad_episodes(ep_trees: list, max_len: int):
    spec = tree_structure(ep_trees[0])
    ep_leaves = [tree_flatten(t)[0] for t in ep_trees]
    num_eps = len(ep_trees)

    padded_leaves = []
    for col_idx, ref in enumerate(ep_leaves[0]):
        if not is_tensor(ref):
            padded_leaves.append(ref)
            continue
        buf = torch.zeros((num_eps, max_len, *ref.shape[1:]), device = ref.device, dtype = ref.dtype)
        for ep_i in range(num_eps):
            t = ep_leaves[ep_i][col_idx]
            if t.shape[0] > 0:
                buf[ep_i, :t.shape[0]] = t
        padded_leaves.append(buf)
    return tree_unflatten(padded_leaves, spec)

def _extract_slot_info(info: dict | None, local_idx: int, batch_size: int) -> dict:
    if not isinstance(info, dict) or not info:
        return {}
    out = {}
    for k, v in info.items():
        if k in ('final_observation', 'final_obs', '_final_observation', '_final_obs'):
            continue
        if (is_tensor(v) or isinstance(v, np.ndarray)) and v.ndim > 0 and v.shape[0] == batch_size:
            out[k] = v[local_idx]
        elif isinstance(v, (list, tuple)) and len(v) == batch_size:
            out[k] = v[local_idx]
        else:
            out[k] = v
    return out

def _make_slot_buf() -> dict[str, Any]:
    return dict(obs = [], actions = [], rewards = [], next_obs = [], terminated = [], truncated = [], extras = {})

def _clear_slot_buf(buf: dict[str, Any]):
    for v in buf.values():
        v.clear()

# step output normalization

def _reduce_step_reward(reward, num_slots: int, device: torch.device) -> Tensor:
    t = reward if is_tensor(reward) else torch.as_tensor(to_numpy(reward), device = device)
    t = t.to(device = device, dtype = torch.float32)
    while t.ndim > 1:
        t = t.sum(dim = -1)
    if t.numel() > num_slots:
        t = t.reshape(num_slots, -1).sum(dim = -1)
    if t.ndim == 0:
        t = t.reshape(1)
    return t.expand(num_slots) if (t.shape[0] == 1 and num_slots > 1) else t

def _step_bool_tensor(val, num_slots: int, device: torch.device) -> Tensor:
    t = val if is_tensor(val) else torch.as_tensor(to_numpy(val), device = device)
    t = t.to(device = device, dtype = torch.bool)
    while t.ndim > 1:
        t = t.any(dim = -1)
    if t.ndim == 0:
        t = t.reshape(1)
    return t.expand(num_slots) if (t.shape[0] == 1 and num_slots > 1) else t

def _step_lengths_tensor(info, num_slots: int, device: torch.device) -> Tensor | None:
    if not isinstance(info, dict):
        return None
    raw = info.get('duration') if exists(info.get('duration')) else info.get('chunk_length')
    if not exists(raw):
        return None
    t = raw if is_tensor(raw) else torch.as_tensor(to_numpy(raw), device = device)
    t = t.to(device = device, dtype = torch.long).reshape(-1)
    if t.numel() == 1 and num_slots > 1:
        return t.expand(num_slots)
    return t if t.numel() == num_slots else None

def _step_success_tensor(info, num_slots: int, device: torch.device) -> Tensor | None:
    succ = maybe_get_success(info, is_vector = True, batch_size = num_slots)
    if not exists(succ):
        return None
    t = succ if is_tensor(succ) else torch.as_tensor(to_numpy(succ), device = device)
    t = t.to(device = device, dtype = torch.bool).reshape(-1)
    if t.numel() == 1 and num_slots > 1:
        return t.expand(num_slots)
    return t if t.numel() == num_slots else None

# default action conversion (runs outside vmap)

def _is_distribution(out) -> bool:
    if isinstance(out, Distribution):
        return True
    if is_tensor(out):
        return False
    return callable(get_attr(out, 'sample')) and (exists(get_attr(out, 'mean')) or exists(get_attr(out, 'probs')))

def _default_act(out, *, action_space, deterministic: bool = False):
    num_discrete = get_attr(action_space, 'n')

    def _convert(val):
        if _is_distribution(val):
            if not deterministic:
                return val.sample()
            if isinstance(val, Bernoulli):
                return (val.probs > 0.5).long()
            if isinstance(val, Categorical):
                return val.probs.argmax(dim = -1)
            probs = get_attr(val, 'probs')
            if exists(probs):
                return probs.argmax(dim = -1) if (probs.ndim >= 2 and probs.shape[-1] > 1) else (probs > 0.5).long()
            return val.mean

        if is_tensor(val) and val.is_floating_point() and val.ndim > 0 and exists(num_discrete) and val.shape[-1] == num_discrete:
            return val.argmax(dim = -1) if deterministic else Categorical(logits = val).sample()

        return val

    return tree_map(_convert, out)

# hidden state initialization

def _init_hidden_state(init_hidden, population: Population, num_slots: int, device: torch.device):
    if not exists(init_hidden) or init_hidden is False:
        return None

    source = init_hidden
    if source is True:
        target = population.template if population.is_population else population.net
        source = getattr(target, 'init_hidden', None)
        if not callable(source):
            raise ValueError('init_hidden=True requires the template module to implement init_hidden(...)')

    if callable(source):
        try:
            sig = inspect.signature(source).parameters
            params = [p for p in sig.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.values())
            has_device_kw = 'device' in sig
        except (TypeError, ValueError):
            params, has_varargs, has_device_kw = [], True, False

        if has_varargs or len(params) >= 2:
            h = _tree_to(source(num_slots, device), device = device)
            return h, _tree_clone(_tree_index(h, 0))
        if len(params) == 1:
            h = _tree_to(source(num_slots, device = device) if has_device_kw else source(num_slots), device = device)
            return h, _tree_clone(_tree_index(h, 0))
        template = _tree_to(source(), device = device)
    else:
        template = _tree_to(source, device = device)

    expanded = tree_map(
        lambda x: x.unsqueeze(0).expand(num_slots, *x.shape).clone() if is_tensor(x) else x,
        template,
    )
    return expanded, _tree_clone(template)

# experience data structures

@dataclass
class Episode:
    member_id: int
    env_id: int
    env_name: str
    episode_index: int
    return_: float
    length: int
    fitness: float
    success: bool | None = None
    obs: Any = None
    actions: Any = None
    rewards: Tensor | None = None
    next_obs: Any = None
    terminated: Tensor | None = None
    truncated: Tensor | None = None
    extras: dict[str, Any] = field(default_factory = dict)
    final_info: dict | None = None

    @property
    def dones(self) -> Tensor | None:
        return (self.terminated | self.truncated) if (exists(self.terminated) and exists(self.truncated)) else None

    def __len__(self) -> int:
        return int(self.rewards.shape[0]) if exists(self.rewards) else self.length

@dataclass
class TransitionBatch:
    obs: Any
    actions: Any
    rewards: Tensor
    next_obs: Any
    terminated: Tensor
    truncated: Tensor
    member_ids: Tensor
    env_ids: Tensor
    episode_ids: Tensor
    extras: dict[str, Any] = field(default_factory = dict)

    @property
    def dones(self) -> Tensor:
        return self.terminated | self.truncated

    def __len__(self) -> int:
        return int(self.rewards.shape[0])

    def to(self, device: torch.device | str) -> TransitionBatch:
        dev = torch.device(device)
        return TransitionBatch(
            obs = _tree_to(self.obs, device = dev),
            actions = _tree_to(self.actions, device = dev),
            rewards = self.rewards.to(dev),
            next_obs = _tree_to(self.next_obs, device = dev),
            terminated = self.terminated.to(dev),
            truncated = self.truncated.to(dev),
            member_ids = self.member_ids.to(dev),
            env_ids = self.env_ids.to(dev),
            episode_ids = self.episode_ids.to(dev),
            extras = {k: _tree_to(v, device = dev) for k, v in self.extras.items()},
        )

@dataclass
class RolloutGrid:
    obs: Any
    actions: Any
    rewards: Tensor
    next_obs: Any
    terminated: Tensor
    truncated: Tensor
    member_ids: Tensor
    env_ids: Tensor
    mask: Tensor
    lengths: Tensor
    extras: dict[str, Any] = field(default_factory = dict)

    @property
    def dones(self) -> Tensor:
        return self.terminated | self.truncated

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.rewards.shape)

    def to(self, device: torch.device | str) -> RolloutGrid:
        dev = torch.device(device)
        return RolloutGrid(
            obs = _tree_to(self.obs, device = dev),
            actions = _tree_to(self.actions, device = dev),
            rewards = self.rewards.to(dev),
            next_obs = _tree_to(self.next_obs, device = dev),
            terminated = self.terminated.to(dev),
            truncated = self.truncated.to(dev),
            member_ids = self.member_ids.to(dev),
            env_ids = self.env_ids.to(dev),
            mask = self.mask.to(dev),
            lengths = self.lengths.to(dev),
            extras = {k: _tree_to(v, device = dev) for k, v in self.extras.items()},
        )

@dataclass
class Rollout:
    fitness: Tensor
    members: tuple[int, ...]
    episode_returns: Tensor
    episode_lengths: Tensor
    episode_member_ids: Tensor
    episode_env_ids: Tensor
    episode_fitness: Tensor
    completed_episodes: Tensor
    env_names: tuple[str, ...]
    env_fitness: dict[str, Tensor]
    num_steps: int
    episode_success: Tensor | None = None
    obs: Any = None
    actions: Any = None
    rewards: Tensor | None = None
    next_obs: Any = None
    terminated: Tensor | None = None
    truncated: Tensor | None = None
    member_ids: Tensor | None = None
    env_ids: Tensor | None = None
    episode_ids: Tensor | None = None
    extras: dict[str, Any] = field(default_factory = dict)
    _grid_shape: tuple[int, ...] | None = field(default = None, repr = False)
    _grid_mask: Tensor | None = field(default = None, repr = False)
    _segment_lengths: Tensor | None = field(default = None, repr = False)
    _segment_member_ids: Tensor | None = field(default = None, repr = False)
    _segment_env_ids: Tensor | None = field(default = None, repr = False)
    _episode_meta: list[dict] | None = field(default = None, repr = False)

    @property
    def has_experience(self) -> bool:
        return exists(self.rewards)

    @property
    def num_episodes(self) -> int:
        return int(self.episode_returns.numel())

    @property
    def dones(self) -> Tensor | None:
        return (self.terminated | self.truncated) if (exists(self.terminated) and exists(self.truncated)) else None

    def __len__(self) -> int:
        return int(self.rewards.shape[0]) if exists(self.rewards) else 0

    def _require_experience(self, op: str):
        if not self.has_experience:
            raise ValueError(f'{op} requires stored experience; run rollout with store=True')

    def summary(self) -> dict[str, Any]:
        has_fit = self.fitness.numel() > 0
        out: dict[str, Any] = dict(
            num_members = len(self.members),
            episodes = self.num_episodes,
            steps = self.num_steps,
            fitness_mean = self.fitness.mean().item() if has_fit else 0.,
            fitness_std = self.fitness.std(unbiased = False).item() if has_fit else 0.,
            fitness_min = self.fitness.min().item() if has_fit else 0.,
            fitness_max = self.fitness.max().item() if has_fit else 0.,
        )
        if exists(self.episode_success) and self.episode_success.numel() > 0:
            out['success_rate'] = self.episode_success.float().mean().item()
        return out

    def grid(self) -> RolloutGrid:
        self._require_experience('grid()')
        if not exists(self._grid_shape):
            raise ValueError('grid() is only available for fixed-step rollouts; use padded() for variable-length episodes')
        gs = self._grid_shape
        rewards = self.rewards.reshape(*gs)
        mask = self._grid_mask.reshape(*gs) if exists(self._grid_mask) else torch.ones(gs, device = rewards.device, dtype = torch.bool)
        lengths = mask.long().sum(dim = -1) if exists(self._grid_mask) else torch.full(gs[:-1], gs[-1], device = rewards.device, dtype = torch.long)
        return RolloutGrid(
            obs = _tree_reshape_lead(self.obs, gs),
            actions = _tree_reshape_lead(self.actions, gs),
            rewards = rewards,
            next_obs = _tree_reshape_lead(self.next_obs, gs),
            terminated = self.terminated.reshape(*gs),
            truncated = self.truncated.reshape(*gs),
            member_ids = self.member_ids.reshape(*gs),
            env_ids = self.env_ids.reshape(*gs),
            mask = mask,
            lengths = lengths,
            extras = {k: _tree_reshape_lead(v, gs) for k, v in self.extras.items()},
        )

    def padded(self) -> RolloutGrid:
        self._require_experience('padded()')
        if exists(self._grid_shape) and len(self._grid_shape) == 2:
            return self.grid()

        lengths = self._segment_lengths
        dev = self.rewards.device
        if not exists(lengths) or lengths.numel() == 0:
            empty_l = torch.zeros(0, device = dev, dtype = torch.long)
            return RolloutGrid(
                obs = self.obs, actions = self.actions, rewards = self.rewards.reshape(0, 0),
                next_obs = self.next_obs, terminated = self.terminated.reshape(0, 0),
                truncated = self.truncated.reshape(0, 0), member_ids = empty_l, env_ids = empty_l,
                mask = torch.zeros((0, 0), device = dev, dtype = torch.bool), lengths = empty_l,
                extras = dict(self.extras),
            )

        seg_lens = lengths.tolist()
        max_len = max(seg_lens)
        offsets = [0]
        for seg_len in seg_lens:
            offsets.append(offsets[-1] + seg_len)

        def _slice_all(tree):
            return [_tree_slice(tree, offsets[i], offsets[i + 1]) for i in range(len(seg_lens))]

        mask = torch.arange(max_len, device = dev).unsqueeze(0) < lengths.to(dev).unsqueeze(1)
        return RolloutGrid(
            obs = _tree_pad_episodes(_slice_all(self.obs), max_len),
            actions = _tree_pad_episodes(_slice_all(self.actions), max_len),
            rewards = _tree_pad_episodes(_slice_all(self.rewards), max_len),
            next_obs = _tree_pad_episodes(_slice_all(self.next_obs), max_len),
            terminated = _tree_pad_episodes(_slice_all(self.terminated), max_len),
            truncated = _tree_pad_episodes(_slice_all(self.truncated), max_len),
            member_ids = self._segment_member_ids.to(dev),
            env_ids = self._segment_env_ids.to(dev),
            mask = mask,
            lengths = lengths.to(dev),
            extras = {k: _tree_pad_episodes(_slice_all(v), max_len) for k, v in self.extras.items()},
        )

    def episodes(self) -> list[Episode]:
        if exists(self._episode_meta):
            out = []
            offset = 0
            for meta in self._episode_meta:
                n = meta['stored_steps']
                end = offset + n
                if self.has_experience and n > 0:
                    obs = _tree_slice(self.obs, offset, end)
                    actions = _tree_slice(self.actions, offset, end)
                    rewards = self.rewards[offset:end]
                    next_obs = _tree_slice(self.next_obs, offset, end)
                    terminated = self.terminated[offset:end]
                    truncated = self.truncated[offset:end]
                    extras = {k: _tree_slice(v, offset, end) for k, v in self.extras.items()}
                else:
                    obs = actions = rewards = next_obs = terminated = truncated = None
                    extras = {}
                offset = end
                out.append(Episode(
                    member_id = meta['member_id'],
                    env_id = meta['env_id'],
                    env_name = self.env_names[meta['env_id']],
                    episode_index = meta['episode_index'],
                    return_ = meta['return_'],
                    length = meta['length'],
                    fitness = meta['fitness'],
                    success = meta['success'],
                    obs = obs, actions = actions, rewards = rewards, next_obs = next_obs,
                    terminated = terminated, truncated = truncated, extras = extras,
                    final_info = meta.get('final_info'),
                ))
            return out

        if not self.has_experience or not exists(self._segment_lengths):
            return []

        out = []
        offset = 0
        for i, seg_len in enumerate(self._segment_lengths.tolist()):
            end = offset + seg_len
            mid = int(self._segment_member_ids[i].item())
            eid = int(self._segment_env_ids[i].item())
            rew = self.rewards[offset:end]
            ret = rew.sum().item()
            out.append(Episode(
                member_id = mid,
                env_id = eid,
                env_name = self.env_names[eid],
                episode_index = i,
                return_ = ret,
                length = seg_len,
                fitness = ret,
                obs = _tree_slice(self.obs, offset, end),
                actions = _tree_slice(self.actions, offset, end),
                rewards = rew,
                next_obs = _tree_slice(self.next_obs, offset, end),
                terminated = self.terminated[offset:end],
                truncated = self.truncated[offset:end],
                extras = {k: _tree_slice(v, offset, end) for k, v in self.extras.items()},
            ))
            offset = end
        return out

    # returns (local_positions_in_self_members, selected_member_ids)

    def _resolve_selected_members(self, selector) -> tuple[list[int], list[int]]:
        n = len(self.members)
        id_to_pos = {m: i for i, m in enumerate(self.members)}

        if is_int_index(selector):
            val = int(selector.item()) if is_tensor(selector) else int(selector)
            if val in id_to_pos:
                return [id_to_pos[val]], [val]
            pos = normalize_index(val, n)
            return [pos], [self.members[pos]]

        if isinstance(selector, slice):
            positions = list(range(n))[selector]
            return positions, [self.members[i] for i in positions]

        if is_tensor(selector) and selector.dtype == torch.bool:
            if selector.shape != (n,):
                raise ValueError(f'boolean mask must have shape ({n},), got {tuple(selector.shape)}')
            positions = selector.nonzero(as_tuple = False).flatten().tolist()
            return positions, [self.members[i] for i in positions]

        items = selector.tolist() if is_tensor(selector) else list(selector)
        if items and all(isinstance(x, bool) for x in items):
            if len(items) != n:
                raise ValueError(f'boolean mask must have length {n}, got {len(items)}')
            positions = [i for i, keep in enumerate(items) if keep]
            return positions, [self.members[i] for i in positions]

        positions, member_ids = [], []
        for raw in items:
            val = int(raw)
            pos = id_to_pos[val] if val in id_to_pos else normalize_index(val, n)
            positions.append(pos)
            member_ids.append(self.members[pos])
        return positions, member_ids

    def select(self, selector) -> Rollout:
        positions, sel_members = self._resolve_selected_members(selector)
        sel_set = set(sel_members)
        pos_t = torch.tensor(positions, dtype = torch.long, device = self.fitness.device)

        ep_mask_dev = torch.tensor([int(m) in sel_set for m in self.episode_member_ids.tolist()], dtype = torch.bool, device = self.episode_returns.device)

        obs = actions = rewards = next_obs = terminated = truncated = member_ids = env_ids = episode_ids = None
        extras: dict[str, Any] = {}
        seg_lens = seg_mids = seg_eids = None

        if self.has_experience:
            t_mask = torch.tensor([int(m) in sel_set for m in self.member_ids.tolist()], dtype = torch.bool)
            idx = t_mask.nonzero(as_tuple = False).flatten()
            obs = _tree_index(self.obs, idx)
            actions = _tree_index(self.actions, idx)
            rewards = self.rewards[idx.to(self.rewards.device)]
            next_obs = _tree_index(self.next_obs, idx)
            terminated = self.terminated[idx.to(self.terminated.device)]
            truncated = self.truncated[idx.to(self.truncated.device)]
            member_ids = self.member_ids[idx.to(self.member_ids.device)]
            env_ids = self.env_ids[idx.to(self.env_ids.device)]
            episode_ids = self.episode_ids[idx.to(self.episode_ids.device)]
            extras = {k: _tree_index(v, idx) for k, v in self.extras.items()}
            new_steps = int(rewards.shape[0])

            if exists(self._segment_member_ids):
                s_mask = torch.tensor([int(m) in sel_set for m in self._segment_member_ids.tolist()], dtype = torch.bool)
                seg_lens = self._segment_lengths[s_mask.to(self._segment_lengths.device)]
                seg_mids = self._segment_member_ids[s_mask.to(self._segment_member_ids.device)]
                seg_eids = self._segment_env_ids[s_mask.to(self._segment_env_ids.device)]
        else:
            new_steps = int(self.episode_lengths[ep_mask_dev].sum().item()) if ep_mask_dev.any() else 0

        ep_meta = [m for m in self._episode_meta if m['member_id'] in sel_set] if exists(self._episode_meta) else None

        return Rollout(
            fitness = self.fitness[pos_t],
            members = tuple(sel_members),
            episode_returns = self.episode_returns[ep_mask_dev],
            episode_lengths = self.episode_lengths[ep_mask_dev],
            episode_member_ids = self.episode_member_ids[ep_mask_dev],
            episode_env_ids = self.episode_env_ids[ep_mask_dev],
            episode_fitness = self.episode_fitness[ep_mask_dev],
            completed_episodes = self.completed_episodes[pos_t.to(self.completed_episodes.device)],
            env_names = self.env_names,
            env_fitness = {k: v[pos_t.to(v.device)] for k, v in self.env_fitness.items()},
            num_steps = new_steps,
            episode_success = self.episode_success[ep_mask_dev] if exists(self.episode_success) else None,
            obs = obs, actions = actions, rewards = rewards, next_obs = next_obs,
            terminated = terminated, truncated = truncated,
            member_ids = member_ids, env_ids = env_ids, episode_ids = episode_ids,
            extras = extras,
            _grid_shape = None,
            _segment_lengths = seg_lens,
            _segment_member_ids = seg_mids,
            _segment_env_ids = seg_eids,
            _episode_meta = ep_meta,
        )

    def __getitem__(self, selector) -> Rollout:
        return self.select(selector)

    def by_member(self) -> dict[int, Rollout]:
        return {m: self.select(m) for m in self.members}

    def sample(self, batch_size: int, *, replace: bool = False, generator: torch.Generator | None = None) -> TransitionBatch:
        self._require_experience('sample()')
        n = len(self)
        if n == 0:
            raise ValueError('cannot sample from an empty Rollout')
        idx = torch.randint(n, (batch_size,), generator = generator) if (replace or batch_size > n) else torch.randperm(n, generator = generator)[:batch_size]
        return self._take_transitions(idx)

    def _take_transitions(self, idx: Tensor) -> TransitionBatch:
        return TransitionBatch(
            obs = _tree_index(self.obs, idx),
            actions = _tree_index(self.actions, idx),
            rewards = self.rewards[idx.to(self.rewards.device)],
            next_obs = _tree_index(self.next_obs, idx),
            terminated = self.terminated[idx.to(self.terminated.device)],
            truncated = self.truncated[idx.to(self.truncated.device)],
            member_ids = self.member_ids[idx.to(self.member_ids.device)],
            env_ids = self.env_ids[idx.to(self.env_ids.device)],
            episode_ids = self.episode_ids[idx.to(self.episode_ids.device)],
            extras = {k: _tree_index(v, idx) for k, v in self.extras.items()},
        )

    def dataloader(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ) -> Iterator[TransitionBatch]:
        self._require_experience('dataloader()')
        n = len(self)
        order = torch.randperm(n, generator = generator) if shuffle else torch.arange(n)
        for start in range(0, n, batch_size):
            end = start + batch_size
            if drop_last and end > n:
                break
            yield self._take_transitions(order[start:end])

    def to(self, device: torch.device | str) -> Rollout:
        dev = torch.device(device)
        return Rollout(
            fitness = self.fitness.to(dev),
            members = self.members,
            episode_returns = self.episode_returns.to(dev),
            episode_lengths = self.episode_lengths.to(dev),
            episode_member_ids = self.episode_member_ids.to(dev),
            episode_env_ids = self.episode_env_ids.to(dev),
            episode_fitness = self.episode_fitness.to(dev),
            completed_episodes = self.completed_episodes.to(dev),
            env_names = self.env_names,
            env_fitness = {k: v.to(dev) for k, v in self.env_fitness.items()},
            num_steps = self.num_steps,
            episode_success = self.episode_success.to(dev) if exists(self.episode_success) else None,
            obs = _tree_to(self.obs, device = dev) if exists(self.obs) else None,
            actions = _tree_to(self.actions, device = dev) if exists(self.actions) else None,
            rewards = self.rewards.to(dev) if exists(self.rewards) else None,
            next_obs = _tree_to(self.next_obs, device = dev) if exists(self.next_obs) else None,
            terminated = self.terminated.to(dev) if exists(self.terminated) else None,
            truncated = self.truncated.to(dev) if exists(self.truncated) else None,
            member_ids = self.member_ids.to(dev) if exists(self.member_ids) else None,
            env_ids = self.env_ids.to(dev) if exists(self.env_ids) else None,
            episode_ids = self.episode_ids.to(dev) if exists(self.episode_ids) else None,
            extras = {k: _tree_to(v, device = dev) for k, v in self.extras.items()},
            _grid_shape = self._grid_shape,
            _grid_mask = self._grid_mask.to(dev) if exists(self._grid_mask) else None,
            _segment_lengths = self._segment_lengths.to(dev) if exists(self._segment_lengths) else None,
            _segment_member_ids = self._segment_member_ids.to(dev) if exists(self._segment_member_ids) else None,
            _segment_env_ids = self._segment_env_ids.to(dev) if exists(self._segment_env_ids) else None,
            _episode_meta = self._episode_meta,
        )

    # write stored episodes or transitions into any replay buffer exposing store_episode() or add()

    def to_buffer(
        self,
        buffer,
        *,
        field_map: Mapping[str, str] | None = None,
        include_extras: bool = True,
    ) -> int:
        self._require_experience('to_buffer()')
        fmap = dict(field_map or {})
        buf_fields = getattr(buffer, 'fieldnames', None)
        buf_meta = getattr(buffer, 'meta_fieldnames', None)
        known_fields = (set(buf_fields) | set(buf_meta)) if (exists(buf_fields) or exists(buf_meta)) else None

        if callable(getattr(buffer, 'store_episode', None)):
            written = 0
            for ep in self.episodes():
                if len(ep) == 0:
                    continue
                raw = dict(
                    obs = ep.obs, state = ep.obs,
                    action = ep.actions, actions = ep.actions,
                    reward = ep.rewards, rewards = ep.rewards,
                    next_obs = ep.next_obs, next_state = ep.next_obs,
                    terminated = ep.terminated, truncated = ep.truncated,
                    done = ep.dones, dones = ep.dones,
                    member_id = ep.member_id, env_id = ep.env_id, fitness = ep.fitness,
                )
                if include_extras:
                    raw.update(ep.extras)

                payload = {dst: raw[src] for src, dst in fmap.items() if src in raw}
                if exists(known_fields):
                    for key in known_fields:
                        if key not in payload and key in raw:
                            payload[key] = raw[key]
                else:
                    for key in ('obs', 'actions', 'rewards', 'next_obs', 'terminated', 'truncated', 'member_id', 'env_id'):
                        if key not in payload and key not in fmap:
                            payload[key] = raw[key]
                    if include_extras:
                        for k, v in ep.extras.items():
                            payload.setdefault(k, v)

                buffer.store_episode(**payload)
                written += 1
            return written

        if callable(getattr(buffer, 'add', None)):
            buffer.add(
                obs = self.obs, actions = self.actions, rewards = self.rewards, next_obs = self.next_obs,
                terminated = self.terminated, truncated = self.truncated,
                member_ids = self.member_ids, env_ids = self.env_ids,
                **self.extras,
            )
            return len(self)

        raise TypeError(f'buffer of type {type(buffer).__name__} must implement store_episode() or add()')

# grouped (k, b) vmap policy runner

class _PolicyRunner:
    def __init__(
        self,
        population: Population,
        *,
        members = None,
        params = None,
        fn: str | Callable | None = None,
        act: Callable | None = None,
        action_space = None,
        deterministic: bool = False,
        use_vmap: bool = True,
        has_hidden: bool = False,
    ):
        self.population = population
        self.fn = fn
        self.act = act
        self.action_space = action_space
        self.deterministic = deterministic
        self.use_vmap = use_vmap
        self.has_hidden = has_hidden

        self._params = params
        self._is_flat_params = is_tensor(params)
        self._is_mapping_params = isinstance(params, Mapping)
        self._is_pp_params = isinstance(params, PopulationParameters)

        pp = population.population_parameters
        if exists(params):
            if self._is_flat_params:
                if params.ndim == 1:
                    self.member_ids, self._params_batched = (0,), False
                elif params.ndim == 2:
                    if exists(members):
                        sel = pp.resolve_members(members, non_empty = True) if pp.is_population else [int(i) for i in members]
                        self._params = params[sel]
                        self.member_ids = tuple(sel)
                    else:
                        self.member_ids = tuple(range(params.shape[0]))
                    self._params_batched = True
                else:
                    raise ValueError(f'flat params must be 1D (D,) or 2D (K, D), got {tuple(params.shape)}')
            elif self._is_mapping_params:
                first = next(iter(params.values()), None)
                k = int(first.shape[0]) if exists(first) else (pp.pop_size or 1)
                self.member_ids, self._params_batched = tuple(range(k)), True
            elif self._is_pp_params:
                if params.is_population:
                    sel = params.resolve_members(members, non_empty = True) if exists(members) else list(range(params.pop_size))
                    self.member_ids, self._params_batched = tuple(sel), True
                else:
                    self.member_ids, self._params_batched = (0,), False
            else:
                raise TypeError(f'unsupported params type {type(params).__name__}')
            self._use_pop_members = False
        elif population.is_population:
            sel = pp.resolve_members(members, non_empty = True) if exists(members) else list(range(population.pop_size))
            self.member_ids, self._params_batched, self._use_pop_members = tuple(sel), True, True
        else:
            if exists(members):
                sel = [normalize_index(members, 1)] if is_int_index(members) else [normalize_index(i, 1) for i in members]
                if not sel:
                    raise ValueError('members cannot be empty')
            self.member_ids, self._params_batched, self._use_pop_members = (0,), False, False

        self.num_members = len(self.member_ids)
        self.device = self._infer_device()

    def _infer_device(self) -> torch.device:
        if self._is_flat_params:
            return self._params.device
        if self._is_mapping_params:
            first = next(iter(self._params.values()), None)
            if is_tensor(first):
                return first.device
        if self._is_pp_params:
            ref = next(iter(self._params.named_parameters_dict().values()), None)
            if is_tensor(ref):
                return ref.device
        ref = next(self.population.parameters(), next(self.population.buffers(), None))
        return ref.device if is_tensor(ref) else torch.device('cpu')

    def _slice_params_for(self, local_ids: list[int]):
        is_all = len(local_ids) == self.num_members and local_ids == list(range(self.num_members))
        if self._is_flat_params:
            return self._params if (not self._params_batched or is_all) else self._params[local_ids]
        if self._is_mapping_params:
            return self._params if is_all else {k: v[local_ids] for k, v in self._params.items()}
        if self._is_pp_params:
            if not self._params_batched:
                return self._params
            pop_ids = [self.member_ids[i] for i in local_ids]
            if len(pop_ids) == self._params.pop_size and pop_ids == list(range(self._params.pop_size)):
                return self._params
            return self._params.sliced(pop_ids, functional = self._params.is_functional)
        return None

    def _apply_act(self, raw_out):
        if exists(self.act):
            act_res = self.act(raw_out)
            if isinstance(act_res, tuple) and len(act_res) == 2 and isinstance(act_res[1], Mapping):
                return act_res[0], dict(act_res[1])
            return act_res, {}
        return _default_act(raw_out, action_space = self.action_space, deterministic = self.deterministic), {}

    def _call_bucket(self, local_ids: list[int], batch_per_member: int, obs_kb, hidden_kb = None):
        pop = self.population
        args = (obs_kb, hidden_kb) if self.has_hidden else (obs_kb,)

        # noop / single unbatched param path: unwrap leading K=1 dim so module sees (B, *obs)

        if not self._params_batched:
            assert len(local_ids) == 1
            single_args = tuple(_tree_reshape_lead(a, (batch_per_member,), old_lead_ndim = 2) for a in args)
            out = pop.call(self.fn, *single_args, params = self._params)
            out_main, next_h = out if self.has_hidden else (out, None)
            actions, extras = self._apply_act(out_main)
            return (
                _tree_reshape_lead(actions, (1, batch_per_member), old_lead_ndim = 1),
                _tree_reshape_lead(next_h, (1, batch_per_member), old_lead_ndim = 1) if self.has_hidden else None,
                {ek: _tree_reshape_lead(ev, (1, batch_per_member), old_lead_ndim = 1) for ek, ev in extras.items()},
            )

        # explicit sequential fallback for non-vmappable modules (including Distribution-returning forwards)

        if not self.use_vmap:
            act_list, hid_list, ext_lists = [], [], {}
            for j, loc_m in enumerate(local_ids):
                sub_args = tuple(_tree_index(a, j) for a in args)
                if self._use_pop_members:
                    res = pop.view(self.member_ids[loc_m]).call(self.fn, *sub_args)
                elif self._is_flat_params:
                    res = pop.call(self.fn, *sub_args, params = self._params[loc_m])
                elif self._is_pp_params:
                    res = pop.call(self.fn, *sub_args, params = self._params.sliced([self.member_ids[loc_m]], functional = self._params.is_functional))
                    res = tree_map(lambda x: x[0] if is_tensor(x) and x.ndim > 0 and x.shape[0] == 1 else x, res)
                else:
                    res = pop.call(self.fn, *sub_args, params = {name: val[loc_m : loc_m + 1] for name, val in self._params.items()}, per_individual = False)
                    res = tree_map(lambda x: x[0] if is_tensor(x) and x.ndim > 0 and x.shape[0] == 1 else x, res)

                raw_out, next_h = res if self.has_hidden else (res, None)
                if self.has_hidden:
                    hid_list.append(next_h)
                act_j, ext_j = self._apply_act(raw_out)
                act_list.append(act_j)
                for ek, ev in ext_j.items():
                    ext_lists.setdefault(ek, []).append(ev)

            return (
                _tree_stack(act_list, dim = 0),
                _tree_stack(hid_list, dim = 0) if self.has_hidden else None,
                {ek: _tree_stack(ev, dim = 0) for ek, ev in ext_lists.items()},
            )

        # optimal grouped (K, B, ...) vmap path — zero weight duplication across env slots

        if self._use_pop_members:
            pop_ids = [self.member_ids[i] for i in local_ids]
            all_ordered = (len(pop_ids) == pop.pop_size and pop_ids == list(range(pop.pop_size)))
            raw = pop.call(self.fn, *args, members = None if all_ordered else pop_ids, per_individual = True)
        else:
            raw = pop.call(self.fn, *args, params = self._slice_params_for(local_ids), per_individual = True)

        return (raw[0], raw[1], None) if self.has_hidden else (raw, None, None)

    def _run_forward(self, obs_batch, slot_local_ids: list[int], hidden_batch = None):
        num_active = len(slot_local_ids)
        pre_acted = (not self._params_batched) or (not self.use_vmap)

        # fast path 1: contiguous uniform blocks [m0]*B + [m1]*B + ... with unique m_i

        is_uniform_contiguous = False
        block_size = 1
        ordered_unique: list[int] = []

        if num_active > 0:
            first_m = slot_local_ids[0]
            b = 0
            while b < num_active and slot_local_ids[b] == first_m:
                b += 1
            if num_active % b == 0:
                k = num_active // b
                seen = set()
                ok = True
                for g in range(k):
                    m = slot_local_ids[g * b]
                    if m in seen or any(slot_local_ids[g * b + off] != m for off in range(1, b)):
                        ok = False
                        break
                    seen.add(m)
                    ordered_unique.append(m)
                if ok:
                    is_uniform_contiguous, block_size = True, b

        if is_uniform_contiguous:
            k = len(ordered_unique)
            obs_kb = _tree_reshape_lead(obs_batch, (k, block_size), old_lead_ndim = 1)
            hid_kb = _tree_reshape_lead(hidden_batch, (k, block_size), old_lead_ndim = 1) if self.has_hidden else None
            main, next_h, ext = self._call_bucket(ordered_unique, block_size, obs_kb, hid_kb)
            flat_main = _tree_reshape_lead(main, (num_active,), old_lead_ndim = 2)
            flat_hid = _tree_reshape_lead(next_h, (num_active,), old_lead_ndim = 2) if self.has_hidden else None
            flat_ext = {ek: _tree_reshape_lead(ev, (num_active,), old_lead_ndim = 2) for ek, ev in ext.items()} if exists(ext) else None
            return flat_main, flat_hid, flat_ext, pre_acted

        # fast path 2: group by member_id and bucket by multiplicity

        groups: dict[int, list[int]] = {}
        for pos, loc_m in enumerate(slot_local_ids):
            groups.setdefault(loc_m, []).append(pos)

        buckets_by_size: dict[int, list[tuple[int, list[int]]]] = {}
        for loc_m, positions in groups.items():
            buckets_by_size.setdefault(len(positions), []).append((loc_m, positions))

        out_buckets: list[tuple[list[int], Any]] = []
        hid_buckets: list[tuple[list[int], Any]] = []
        ext_buckets: dict[str, list[tuple[list[int], Any]]] = {}

        for b, entries in buckets_by_size.items():
            local_ids = [m for m, _ in entries]
            flat_pos = [p for _, ps in entries for p in ps]
            pos_t = torch.tensor(flat_pos, dtype = torch.long)
            k = len(local_ids)

            obs_kb = _tree_reshape_lead(_tree_index(obs_batch, pos_t), (k, b), old_lead_ndim = 1)
            hid_kb = _tree_reshape_lead(_tree_index(hidden_batch, pos_t), (k, b), old_lead_ndim = 1) if self.has_hidden else None
            main, next_h, ext = self._call_bucket(local_ids, b, obs_kb, hid_kb)

            out_buckets.append((flat_pos, _tree_reshape_lead(main, (k * b,), old_lead_ndim = 2)))
            if self.has_hidden:
                hid_buckets.append((flat_pos, _tree_reshape_lead(next_h, (k * b,), old_lead_ndim = 2)))
            if exists(ext):
                for ek, ev in ext.items():
                    ext_buckets.setdefault(ek, []).append((flat_pos, _tree_reshape_lead(ev, (k * b,), old_lead_ndim = 2)))

        flat_main = _tree_scatter(num_active, out_buckets)
        flat_hid = _tree_scatter(num_active, hid_buckets) if self.has_hidden else None
        flat_ext = {ek: _tree_scatter(num_active, eb) for ek, eb in ext_buckets.items()} if pre_acted else None
        return flat_main, flat_hid, flat_ext, pre_acted

    def step(self, obs_batch, slot_local_ids: list[int], hidden_batch = None):
        obs_dev = _tree_to(obs_batch, device = self.device)
        hid_dev = _tree_to(hidden_batch, device = self.device) if self.has_hidden else None

        main, next_hidden, extras, pre_acted = self._run_forward(obs_dev, slot_local_ids, hid_dev)
        if pre_acted:
            return main, next_hidden, default(extras, {})

        actions, extras = self._apply_act(main)
        return actions, next_hidden, extras

# view of _PolicyRunner restricted to a subset of local member indices (for wave scheduling when E < P)

class _SliceRunner:
    def __init__(self, base: _PolicyRunner, local_slice: list[int]):
        self.base = base
        self.local_slice = local_slice
        self.member_ids = tuple(base.member_ids[i] for i in local_slice)
        self.num_members = len(local_slice)
        self.device = base.device
        self.population = base.population
        self.has_hidden = base.has_hidden

    def step(self, obs_batch, slot_local_ids: list[int], hidden_batch = None):
        return self.base.step(obs_batch, [self.local_slice[i] for i in slot_local_ids], hidden_batch)

# fitness reduction & pool stepping helpers

def _compute_episode_fitness(ep: Episode, fitness_fn) -> float:
    if not exists(fitness_fn) or fitness_fn == 'return':
        return float(ep.return_)
    if fitness_fn == 'length':
        return float(ep.length)
    if fitness_fn == 'success':
        return 1. if ep.success else 0.
    if callable(fitness_fn):
        val = fitness_fn(ep)
        return float(val.item()) if is_tensor(val) else float(val)
    raise ValueError(f'unsupported fitness_fn {fitness_fn!r}')

def _aggregate_member_fitness(
    num_members: int,
    completed_fits: list[list[float]],
    partial_fits: list[list[float]],
    agg,
    device: torch.device,
) -> Tensor:
    vals = []
    for m in range(num_members):
        scores = completed_fits[m] or partial_fits[m]
        if not scores:
            vals.append(0.)
            continue
        vals.append(float(reduce_pop(torch.tensor(scores, dtype = torch.float32), agg).item()))
    return torch.tensor(vals, dtype = torch.float32, device = device)

def _gather_pool_obs(pool: EnvPool, obs_list: list, active_slots: list[int], all_active: bool):
    if len(pool.envs) == 1:
        obs0 = obs_list[0]
        return obs0 if all_active else _tree_index(obs0, torch.tensor(active_slots, dtype = torch.long))

    pieces = []
    for k in active_slots:
        e = pool.slot_to_env[k]
        pieces.append(_tree_index(obs_list[e], k - pool.env_slot_offsets[e]))
    return _tree_stack(pieces, dim = 0)

def _route_env_actions(pool: EnvPool, env_idx: int, actions_batch, active_slots: list[int], positions: dict[int, int] | None, all_active: bool):
    if len(pool.envs) == 1 and all_active:
        return actions_batch, None

    e_slots = [k for k in active_slots if pool.slot_to_env[k] == env_idx]
    if not e_slots:
        return None, []

    off = pool.env_slot_offsets[env_idx]
    local_indices = [k - off for k in e_slots]
    pos_list = e_slots if not exists(positions) else [positions[k] for k in e_slots]
    sub_actions = _tree_index(actions_batch, torch.tensor(pos_list, dtype = torch.long))

    n_env = pool.env_slot_counts[env_idx]
    if (len(local_indices) == n_env and local_indices == list(range(n_env))) or pool._can_step_at[env_idx]:
        return sub_actions, local_indices

    # rigid vec env without step_at: scatter into full-size action buffer with zeros on idle slots

    full = _tree_zeros_like_batch(sub_actions, n_env)
    loc_t = torch.tensor(local_indices, dtype = torch.long)

    def _place(dst, src):
        if is_tensor(dst):
            dst[loc_t.to(dst.device)] = src.to(dst.device, dst.dtype)

    tree_map(_place, full, sub_actions)
    return full, local_indices

def _step_pool(
    pool: EnvPool,
    obs_list: list,
    actions,
    active_slots: list[int],
    positions: dict[int, int] | None,
    all_active: bool,
    dev: torch.device,
    *,
    need_infos: bool,
    next_step_reset: list[bool] | None = None,
):
    num_active = len(active_slots)
    next_obs_buckets, rew_buckets, term_buckets, trunc_buckets, len_buckets, succ_buckets = [], [], [], [], [], []
    has_custom_len = has_step_succ = False
    step_infos: list[dict | None] | None = [None] * num_active if need_infos else None

    for e_idx in range(len(pool.envs)):
        e_actions, local_indices = _route_env_actions(pool, e_idx, actions, active_slots, positions, all_active)
        if not exists(e_actions):
            continue

        (e_obs, e_rew, e_term, e_trunc, e_info), used_step_at = pool.step_sub_env(e_idx, _tree_to(e_actions, device = pool.device), local_indices)

        n_out = len(local_indices) if used_step_at else pool.env_slot_counts[e_idx]
        e_rew_t = _reduce_step_reward(e_rew, n_out, dev)
        e_term_t = _step_bool_tensor(e_term, n_out, dev)
        e_trunc_t = _step_bool_tensor(e_trunc, n_out, dev)
        e_true_next = _tree_where_done(e_term_t | e_trunc_t, maybe_get_final_observation(e_info), e_obs)

        if used_step_at:
            for pos_j, loc in enumerate(local_indices):
                obs_list[e_idx] = write_slot_obs(obs_list[e_idx], _tree_index(e_obs, pos_j), loc)
        else:
            obs_list[e_idx] = e_obs
            if exists(next_step_reset):
                off_ns = pool.env_slot_offsets[e_idx]
                for loc_ns in range(pool.env_slot_counts[e_idx]):
                    next_step_reset[off_ns + loc_ns] = False

        e_lens_t = _step_lengths_tensor(e_info, n_out, dev)
        e_succ_t = _step_success_tensor(e_info, n_out, dev)
        has_custom_len |= exists(e_lens_t)
        has_step_succ |= exists(e_succ_t)

        if len(pool.envs) == 1 and all_active:
            pos_list = active_slots
            next_obs_buckets.append((pos_list, e_true_next))
            rew_buckets.append((pos_list, e_rew_t))
            term_buckets.append((pos_list, e_term_t))
            trunc_buckets.append((pos_list, e_trunc_t))
            if exists(e_lens_t):
                len_buckets.append((pos_list, e_lens_t))
            if exists(e_succ_t):
                succ_buckets.append((pos_list, e_succ_t))
            if exists(step_infos):
                step_infos = [_extract_slot_info(e_info, i, n_out) for i in range(n_out)]
        else:
            off = pool.env_slot_offsets[e_idx]
            pos_list = [positions[off + loc] if exists(positions) else (off + loc) for loc in local_indices]
            out_sel = list(range(len(local_indices))) if used_step_at else local_indices
            sel_t = torch.tensor(out_sel, dtype = torch.long)
            sel_dev = sel_t.to(dev)
            next_obs_buckets.append((pos_list, _tree_index(e_true_next, sel_t)))
            rew_buckets.append((pos_list, e_rew_t[sel_dev]))
            term_buckets.append((pos_list, e_term_t[sel_dev]))
            trunc_buckets.append((pos_list, e_trunc_t[sel_dev]))
            if exists(e_lens_t):
                len_buckets.append((pos_list, e_lens_t[sel_dev]))
            if exists(e_succ_t):
                succ_buckets.append((pos_list, e_succ_t[sel_dev]))
            if exists(step_infos):
                for j, pos_k in enumerate(pos_list):
                    step_infos[pos_k] = _extract_slot_info(e_info, out_sel[j], n_out)

    if len(next_obs_buckets) == 1 and len(next_obs_buckets[0][0]) == num_active and next_obs_buckets[0][0] == list(range(num_active)):
        return (
            next_obs_buckets[0][1], rew_buckets[0][1], term_buckets[0][1], trunc_buckets[0][1],
            len_buckets[0][1] if len_buckets else None,
            succ_buckets[0][1] if succ_buckets else None,
            step_infos, has_step_succ,
        )

    return (
        _tree_scatter(num_active, next_obs_buckets),
        _tree_scatter(num_active, rew_buckets),
        _tree_scatter(num_active, term_buckets),
        _tree_scatter(num_active, trunc_buckets),
        _tree_scatter(num_active, len_buckets) if has_custom_len else None,
        _tree_scatter(num_active, succ_buckets) if has_step_succ else None,
        step_infos, has_step_succ,
    )

def _accum_slot_stats(
    ep_returns: Tensor,
    ep_lengths: Tensor,
    ep_steps: Tensor,
    ep_discounts: Tensor,
    ep_success: Tensor,
    rew_det: Tensor,
    step_len_t: Tensor | None,
    step_succ_t: Tensor | None,
    *,
    gamma: float,
    active_slots_t: Tensor | None,
    valid_dev: Tensor | None,
) -> Tensor:
    # vectorized GPU-native episode accumulation — zero CPU syncs on non-done steps

    if not exists(active_slots_t) and not exists(valid_dev):
        ep_returns.addcmul_(ep_discounts, rew_det)
        if exists(step_len_t):
            ep_lengths.add_(step_len_t)
            if gamma != 1.:
                ep_discounts.mul_(torch.pow(gamma, step_len_t.float()))
        else:
            ep_lengths.add_(1)
            if gamma != 1.:
                ep_discounts.mul_(gamma)
        ep_steps.add_(1)
        if exists(step_succ_t):
            ep_success |= step_succ_t
        return ep_steps

    num_active = rew_det.shape[0]
    idx_t = active_slots_t if exists(active_slots_t) else torch.arange(ep_returns.shape[0], dtype = torch.long, device = ep_returns.device)
    delta_r = ep_discounts[idx_t] * rew_det
    delta_l = step_len_t if exists(step_len_t) else torch.ones(num_active, dtype = torch.long, device = ep_returns.device)

    if exists(valid_dev):
        v_f, v_l = valid_dev.float(), valid_dev.long()
        ep_returns[idx_t] = ep_returns[idx_t] + delta_r * v_f
        ep_lengths[idx_t] = ep_lengths[idx_t] + delta_l * v_l
        ep_steps[idx_t] = ep_steps[idx_t] + v_l
        if gamma != 1.:
            ep_discounts[idx_t] = ep_discounts[idx_t] * torch.where(valid_dev, torch.pow(gamma, delta_l.float()), 1.)
        if exists(step_succ_t):
            ep_success[idx_t] = ep_success[idx_t] | (step_succ_t & valid_dev)
    else:
        ep_returns[idx_t] = ep_returns[idx_t] + delta_r
        ep_lengths[idx_t] = ep_lengths[idx_t] + delta_l
        ep_steps[idx_t] = ep_steps[idx_t] + 1
        if gamma != 1.:
            ep_discounts[idx_t] = ep_discounts[idx_t] * torch.pow(gamma, delta_l.float())
        if exists(step_succ_t):
            ep_success[idx_t] = ep_success[idx_t] | step_succ_t

    return ep_steps[idx_t]

# single-pool fixed-step rollout engine

def _rollout_steps(
    pool: EnvPool,
    runner: _PolicyRunner,
    *,
    steps: int,
    env_id: int,
    env_name: str,
    seed: int | None,
    reset: bool,
    gamma: float,
    agg,
    fitness_fn,
    init_hidden,
    store: bool,
    storage_device: torch.device,
    detach: bool,
    on_step: Callable | None,
    on_episode: Callable | None,
) -> Rollout:
    assert steps >= 1, f'steps must be >= 1, got {steps}'
    P, E = runner.num_members, pool.num_envs
    need_ep_buf = callable(fitness_fn) or exists(on_episode)

    # when E < P, run sequential waves of <= E members so every member gets `steps` transitions

    if E < P:
        waves = [
            _rollout_steps_fit(
                pool, _SliceRunner(runner, list(range(start, min(start + E, P)))),
                steps = steps, env_id = env_id, env_name = env_name,
                seed = seed, reset = True, gamma = gamma, agg = agg,
                fitness_fn = fitness_fn, init_hidden = init_hidden,
                store = store, storage_device = storage_device,
                detach = detach, on_step = on_step, on_episode = on_episode,
                need_ep_buf = need_ep_buf,
            )
            for start in range(0, P, E)
        ]
        return _concat_member_rollouts(waves, runner.member_ids, env_names = (env_name,), grid_shape = (P, 1, steps) if store else None)

    return _rollout_steps_fit(
        pool, runner,
        steps = steps, env_id = env_id, env_name = env_name,
        seed = seed, reset = reset, gamma = gamma, agg = agg,
        fitness_fn = fitness_fn, init_hidden = init_hidden,
        store = store, storage_device = storage_device,
        detach = detach, on_step = on_step, on_episode = on_episode,
        need_ep_buf = need_ep_buf,
    )

def _rollout_steps_fit(
    pool: EnvPool,
    runner: _PolicyRunner | _SliceRunner,
    *,
    steps: int,
    env_id: int,
    env_name: str,
    seed: int | None,
    reset: bool,
    gamma: float,
    agg,
    fitness_fn,
    init_hidden,
    store: bool,
    storage_device: torch.device,
    detach: bool,
    on_step: Callable | None,
    on_episode: Callable | None,
    need_ep_buf: bool,
) -> Rollout:
    P, E = runner.num_members, pool.num_envs
    member_ids = runner.member_ids

    # assign active slots contiguously per member: [0..0, 1..1, ..., P-1..P-1]

    if E >= P:
        base_b, rem = divmod(E, P)
        counts = [base_b + (1 if m < rem else 0) for m in range(P)]
        active_slots = list(range(E))
        slot_local_ids = [m for m, c in enumerate(counts) for _ in range(c)]
        uniform_grid, grid_b = (rem == 0), base_b
    else:
        active_slots, slot_local_ids = list(range(P)), list(range(P))
        uniform_grid, grid_b = True, 1

    num_active = len(active_slots)
    all_active = (num_active == E)
    positions = None if all_active else {k: i for i, k in enumerate(active_slots)}
    slot_member_global = torch.tensor([member_ids[m] for m in slot_local_ids], dtype = torch.long, device = storage_device)
    slot_env_t = torch.full((num_active,), env_id, dtype = torch.long, device = storage_device)

    if reset or not pool.has_state:
        pool.reset(seed = seed)

    hidden = hidden_template = None
    if runner.has_hidden:
        if not reset and exists(pool._hidden):
            hidden, hidden_template = pool._hidden
        else:
            hidden, hidden_template = _init_hidden_state(init_hidden, runner.population, E, runner.device)

    obs_list = pool._obs
    dev = runner.device
    if pool._ep_returns.device != dev:
        pool._ep_returns = pool._ep_returns.to(dev)
        pool._ep_lengths = pool._ep_lengths.to(dev)
        pool._ep_steps = pool._ep_steps.to(dev)
        pool._ep_discounts = pool._ep_discounts.to(dev)
        pool._ep_success = pool._ep_success.to(dev)

    ep_returns, ep_lengths, ep_steps = pool._ep_returns, pool._ep_lengths, pool._ep_steps
    ep_discounts, ep_success = pool._ep_discounts, pool._ep_success
    latched_done, next_step_pending = pool._step_slots_done, pool._next_step_pending
    active_slots_t = None if all_active else torch.tensor(active_slots, dtype = torch.long, device = dev)

    completed_fits: list[list[float]] = [[] for _ in range(P)]
    ep_records_ret: list[float] = []
    ep_records_len: list[int] = []
    ep_records_mid: list[int] = []
    ep_records_fit: list[float] = []
    ep_records_succ: list[bool] = []
    saw_success = False
    ep_counter = [0] * P

    slot_ep_bufs = [_make_slot_buf() for _ in range(num_active)] if need_ep_buf else None

    step_obs, step_actions, step_rewards, step_next_obs, step_term, step_trunc, step_valid = [], [], [], [], [], [], []
    step_extras: dict[str, list] = {}
    any_invalid_step = False
    total_transitions = 0

    for _ in range(steps):
        obs_batch = _gather_pool_obs(pool, obs_list, active_slots, all_active)
        hid_active = (hidden if all_active else _tree_index(hidden, torch.tensor(active_slots, dtype = torch.long))) if runner.has_hidden else None

        actions, next_hid, extras = runner.step(obs_batch, slot_local_ids, hid_active)
        if runner.has_hidden:
            hidden = next_hid if all_active else _tree_update_slots(hidden, active_slots, next_hid)

        true_next_batch, rew_batch, term_batch, trunc_batch, step_len_t, step_succ_t, step_infos, step_has_succ = _step_pool(
            pool, obs_list, actions, active_slots, positions, all_active, dev,
            need_infos = (need_ep_buf or exists(on_step)),
        )
        saw_success |= step_has_succ
        done_batch = term_batch | trunc_batch

        has_skipped = bool(latched_done.any() or next_step_pending.any())
        if has_skipped:
            any_invalid_step = True
            valid_dev = torch.as_tensor(~(latched_done[active_slots] | next_step_pending[active_slots]), dtype = torch.bool, device = dev)
            for slot_k in active_slots:
                if next_step_pending[slot_k]:
                    next_step_pending[slot_k] = False
        else:
            valid_dev = None

        if store:
            step_obs.append(_tree_to(obs_batch, device = storage_device, detach = detach))
            step_actions.append(_tree_to(actions, device = storage_device, detach = detach))
            step_rewards.append(_tree_to(rew_batch, device = storage_device, detach = detach))
            step_next_obs.append(_tree_to(true_next_batch, device = storage_device, detach = detach))
            step_term.append(_tree_to(term_batch, device = storage_device, detach = True))
            step_trunc.append(_tree_to(trunc_batch, device = storage_device, detach = True))
            if exists(valid_dev):
                step_valid.append(valid_dev.to(storage_device))
            elif any_invalid_step:
                step_valid.append(torch.ones(num_active, dtype = torch.bool, device = storage_device))
            else:
                step_valid.append(None)
            for ek, ev in extras.items():
                step_extras.setdefault(ek, []).append(_tree_to(ev, device = storage_device, detach = detach))

        total_transitions += num_active

        if exists(on_step):
            on_step(dict(
                obs = obs_batch, actions = actions, rewards = rew_batch, next_obs = true_next_batch,
                terminated = term_batch, truncated = trunc_batch,
                member_ids = slot_member_global, env_ids = slot_env_t,
                extras = extras, infos = step_infos,
            ))

        rew_det = rew_batch.detach()
        _accum_slot_stats(
            ep_returns, ep_lengths, ep_steps, ep_discounts, ep_success,
            rew_det, step_len_t, step_succ_t,
            gamma = gamma, active_slots_t = active_slots_t, valid_dev = valid_dev,
        )

        if need_ep_buf:
            rew_cpu = rew_det.cpu().tolist()
            term_cpu = term_batch.detach().cpu().tolist()
            trunc_cpu = trunc_batch.detach().cpu().tolist()
            for pos_k in range(num_active):
                if exists(valid_dev) and not bool(valid_dev[pos_k]):
                    continue
                buf = slot_ep_bufs[pos_k]
                buf['obs'].append(_tree_to(_tree_index(obs_batch, pos_k), device = storage_device, detach = True))
                buf['actions'].append(_tree_to(_tree_index(actions, pos_k), device = storage_device, detach = True))
                buf['rewards'].append(float(rew_cpu[pos_k]))
                buf['next_obs'].append(_tree_to(_tree_index(true_next_batch, pos_k), device = storage_device, detach = True))
                buf['terminated'].append(bool(term_cpu[pos_k]))
                buf['truncated'].append(bool(trunc_cpu[pos_k]))
                for ek, ev in extras.items():
                    buf['extras'].setdefault(ek, []).append(_tree_to(_tree_index(ev, pos_k), device = storage_device, detach = True))

        eff_done = (done_batch & valid_dev) if exists(valid_dev) else done_batch
        if bool(eff_done.any()):
            done_positions = eff_done.nonzero(as_tuple = False).flatten().tolist()
            done_slots = [active_slots[p] for p in done_positions]
            done_slots_t = torch.tensor(done_slots, dtype = torch.long, device = dev)
            done_rets_cpu = ep_returns[done_slots_t].detach().cpu().tolist()
            done_lens_cpu = ep_lengths[done_slots_t].detach().cpu().tolist()
            done_succ_cpu = ep_success[done_slots_t].detach().cpu().tolist() if saw_success else None

            for j, pos_k in enumerate(done_positions):
                slot_k = done_slots[j]
                loc_m = slot_local_ids[pos_k]
                mid = member_ids[loc_m]
                ep_ret = float(done_rets_cpu[j])
                ep_len = int(done_lens_cpu[j])
                ep_succ = bool(done_succ_cpu[j]) if saw_success else None

                ep_obj = Episode(
                    member_id = mid, env_id = env_id, env_name = env_name,
                    episode_index = ep_counter[loc_m], return_ = ep_ret, length = ep_len,
                    fitness = ep_ret, success = ep_succ,
                    final_info = step_infos[pos_k] if need_ep_buf else None,
                )
                if need_ep_buf:
                    buf = slot_ep_bufs[pos_k]
                    ep_obj.obs = _tree_stack(buf['obs'], dim = 0)
                    ep_obj.actions = _tree_stack(buf['actions'], dim = 0)
                    ep_obj.rewards = torch.tensor(buf['rewards'], dtype = torch.float32, device = storage_device)
                    ep_obj.next_obs = _tree_stack(buf['next_obs'], dim = 0)
                    ep_obj.terminated = torch.tensor(buf['terminated'], dtype = torch.bool, device = storage_device)
                    ep_obj.truncated = torch.tensor(buf['truncated'], dtype = torch.bool, device = storage_device)
                    ep_obj.extras = {ek: _tree_stack(ev, dim = 0) for ek, ev in buf['extras'].items()}
                    _clear_slot_buf(buf)

                ep_fit = _compute_episode_fitness(ep_obj, fitness_fn)
                ep_obj.fitness = ep_fit
                if exists(on_episode):
                    on_episode(ep_obj)

                completed_fits[loc_m].append(ep_fit)
                ep_records_ret.append(ep_ret)
                ep_records_len.append(ep_len)
                ep_records_mid.append(mid)
                ep_records_fit.append(ep_fit)
                ep_records_succ.append(bool(ep_succ))
                ep_counter[loc_m] += 1

                e_idx = pool.slot_to_env[slot_k]
                if not pool._autoresets[e_idx] or pool._is_next_step[e_idx]:
                    loc = slot_k - pool.env_slot_offsets[e_idx]
                    out = pool.reset_sub_env_slot(e_idx, loc)
                    if exists(out):
                        obs_list[e_idx] = out[0] if pool.env_slot_counts[e_idx] == 1 else write_slot_obs(obs_list[e_idx], out[0], loc)
                    elif pool._is_next_step[e_idx]:
                        next_step_pending[slot_k] = True
                    else:
                        latched_done[slot_k] = True

            if runner.has_hidden:
                hidden = _tree_reset_slots(hidden, done_slots_t, hidden_template)
            ep_returns[done_slots_t] = 0.
            ep_lengths[done_slots_t] = 0
            ep_steps[done_slots_t] = 0
            ep_discounts[done_slots_t] = 1.
            ep_success[done_slots_t] = False

            for e_idx in range(len(pool.envs)):
                if pool._autoresets[e_idx]:
                    continue
                off, cnt = pool.env_slot_offsets[e_idx], pool.env_slot_counts[e_idx]
                if cnt > 1 and latched_done[off : off + cnt].all():
                    obs_list[e_idx], _ = _reset_env_with_seeds(pool.envs[e_idx], None)
                    latched_done[off : off + cnt] = False

    if runner.has_hidden:
        pool._hidden = (hidden, hidden_template)

    # partial fallback fitness for members that didn't finish an episode in `steps`

    partial_fits: list[list[float]] = [[] for _ in range(P)]
    if any(not c for c in completed_fits):
        ep_steps_cpu = ep_steps.detach().cpu().tolist()
        ep_ret_cpu = ep_returns.detach().cpu().tolist()
        ep_len_cpu = ep_lengths.detach().cpu().tolist()
        ep_suc_cpu = ep_success.detach().cpu().tolist()
        for pos_k, slot_k in enumerate(active_slots):
            if ep_steps_cpu[slot_k] <= 0:
                continue
            loc_m = slot_local_ids[pos_k]
            if fitness_fn == 'length':
                partial_fits[loc_m].append(float(ep_len_cpu[slot_k]))
            elif fitness_fn == 'success':
                partial_fits[loc_m].append(1. if ep_suc_cpu[slot_k] else 0.)
            else:
                partial_fits[loc_m].append(float(ep_ret_cpu[slot_k]))

    fitness = _aggregate_member_fitness(P, completed_fits, partial_fits, agg, runner.device)

    obs_out = act_out = rew_out = next_out = term_out = trunc_out = mid_out = eid_out = epid_out = None
    extras_out: dict[str, Any] = {}
    grid_shape = grid_mask = seg_lens = seg_mids = seg_eids = None

    if store:
        def _pack_st(seq):
            return _tree_reshape_lead(_tree_stack(seq, dim = 1), (num_active * steps,), old_lead_ndim = 2)

        obs_out = _pack_st(step_obs)
        act_out = _pack_st(step_actions)
        rew_out = _pack_st(step_rewards)
        next_out = _pack_st(step_next_obs)
        term_out = _pack_st(step_term)
        trunc_out = _pack_st(step_trunc)
        if any_invalid_step:
            grid_mask = _pack_st([
                v if exists(v) else torch.ones(num_active, dtype = torch.bool, device = storage_device)
                for v in step_valid
            ])
        extras_out = {k: _pack_st(v) for k, v in step_extras.items()}

        mid_out = slot_member_global.unsqueeze(1).expand(num_active, steps).reshape(-1)
        eid_out = slot_env_t.unsqueeze(1).expand(num_active, steps).reshape(-1)
        epid_out = torch.arange(num_active, dtype = torch.long, device = storage_device).unsqueeze(1).expand(num_active, steps).reshape(-1)

        grid_shape = (P, grid_b, steps) if uniform_grid else (num_active, steps)
        seg_lens = torch.full((num_active,), steps, dtype = torch.long, device = storage_device)
        seg_mids, seg_eids = slot_member_global, slot_env_t

    return Rollout(
        fitness = fitness,
        members = member_ids,
        episode_returns = torch.tensor(ep_records_ret, dtype = torch.float32, device = runner.device),
        episode_lengths = torch.tensor(ep_records_len, dtype = torch.long, device = runner.device),
        episode_member_ids = torch.tensor(ep_records_mid, dtype = torch.long, device = runner.device),
        episode_env_ids = torch.full((len(ep_records_ret),), env_id, dtype = torch.long, device = runner.device),
        episode_fitness = torch.tensor(ep_records_fit, dtype = torch.float32, device = runner.device),
        completed_episodes = torch.tensor([len(c) for c in completed_fits], dtype = torch.long, device = runner.device),
        env_names = (env_name,),
        env_fitness = {env_name: fitness},
        num_steps = total_transitions,
        episode_success = torch.tensor(ep_records_succ, dtype = torch.bool, device = runner.device) if saw_success else None,
        obs = obs_out, actions = act_out, rewards = rew_out, next_obs = next_out,
        terminated = term_out, truncated = trunc_out,
        member_ids = mid_out, env_ids = eid_out, episode_ids = epid_out,
        extras = extras_out,
        _grid_shape = grid_shape, _grid_mask = grid_mask,
        _segment_lengths = seg_lens, _segment_member_ids = seg_mids, _segment_env_ids = seg_eids,
    )

# single-pool episodic work-stealing rollout engine

def _rollout_episodes(
    pool: EnvPool,
    runner: _PolicyRunner,
    *,
    num_episodes: int,
    max_steps: int | None,
    env_id: int,
    env_name: str,
    seed: int | None,
    gamma: float,
    agg,
    fitness_fn,
    init_hidden,
    store: bool,
    storage_device: torch.device,
    detach: bool,
    on_step: Callable | None,
    on_episode: Callable | None,
) -> Rollout:
    assert num_episodes >= 1, f'episodes must be >= 1, got {num_episodes}'
    if exists(max_steps):
        assert max_steps >= 1, f'max_steps must be >= 1, got {max_steps}'

    P, E = runner.num_members, pool.num_envs
    member_ids = runner.member_ids
    need_ep_transitions = store or callable(fitness_fn) or exists(on_episode)

    # initial slot assignment + episode-major work-stealing queue

    slot_job: list[tuple[int, int] | None] = [None] * E
    pending: deque[tuple[int, int]] = deque()

    if E >= P:
        base_b, rem = divmod(E, P)
        slot_cursor = 0
        assigned_per_m = [0] * P
        for m in range(P):
            want = min(num_episodes, base_b + (1 if m < rem else 0))
            for ep_i in range(want):
                slot_job[slot_cursor] = (m, ep_i)
                slot_cursor += 1
            assigned_per_m[m] = want
        for ep_i in range(min(assigned_per_m), num_episodes):
            for m in range(P):
                if ep_i >= assigned_per_m[m]:
                    pending.append((m, ep_i))
    else:
        for ep_i in range(num_episodes):
            for m in range(P):
                pending.append((m, ep_i))
        for k in range(E):
            if pending:
                slot_job[k] = pending.popleft()

    # initial CRN-seeded reset: seed depends only on (seed, env_id, ep_idx)

    pool.clear_rollout_state()
    obs_list = []
    for e_idx, env in enumerate(pool.envs):
        off, cnt = pool.env_slot_offsets[e_idx], pool.env_slot_counts[e_idx]
        seeds = (
            [mix_seed(seed, env_id, slot_job[off + loc][1]) if exists(slot_job[off + loc]) else mix_seed(seed, env_id, 0) for loc in range(cnt)]
            if exists(seed) else None
        )
        obs, _ = _reset_env_with_seeds(env, seeds)
        obs_list.append(obs)

    hidden, hidden_template = _init_hidden_state(init_hidden, runner.population, E, runner.device) if runner.has_hidden else (None, None)

    dev = runner.device
    waiting_reset = [False] * E
    next_step_reset = [False] * E
    last_action_sample = None

    ep_returns = torch.zeros(E, dtype = torch.float32, device = dev)
    ep_lengths = torch.zeros(E, dtype = torch.long, device = dev)
    ep_steps = torch.zeros(E, dtype = torch.long, device = dev)
    ep_discounts = torch.ones(E, dtype = torch.float32, device = dev)
    ep_success = torch.zeros(E, dtype = torch.bool, device = dev)
    saw_success = False

    slot_bufs = [_make_slot_buf() for _ in range(E)] if need_ep_transitions else None
    finished_episodes: list[tuple[int, int, Episode, dict | None]] = []
    completed_fits: list[list[float]] = [[] for _ in range(P)]
    total_transitions = 0

    while True:
        # group-reset non-autoresetting sub-envs once all their active slots finish

        for e_idx in range(len(pool.envs)):
            off, cnt = pool.env_slot_offsets[e_idx], pool.env_slot_counts[e_idx]
            has_waiting = any(waiting_reset[off + loc] for loc in range(cnt))
            has_running = any(exists(slot_job[off + loc]) and not waiting_reset[off + loc] for loc in range(cnt))
            if has_waiting and not has_running:
                seeds = (
                    [mix_seed(seed, env_id, slot_job[off + loc][1]) if exists(slot_job[off + loc]) else mix_seed(seed, env_id, 0) for loc in range(cnt)]
                    if exists(seed) else None
                )
                obs_list[e_idx], _ = _reset_env_with_seeds(pool.envs[e_idx], seeds)
                for loc in range(cnt):
                    waiting_reset[off + loc] = False

        # flush NEXT_STEP sub-envs where every live slot is pending its autoreset step

        for e_idx in range(len(pool.envs)):
            off, cnt = pool.env_slot_offsets[e_idx], pool.env_slot_counts[e_idx]
            has_ns = any(next_step_reset[off + loc] for loc in range(cnt))
            has_live = any(exists(slot_job[off + loc]) and not waiting_reset[off + loc] and not next_step_reset[off + loc] for loc in range(cnt))
            if has_ns and not has_live and exists(last_action_sample):
                dummy_act = _tree_zeros_like_batch(last_action_sample, cnt)
                (e_obs, *_), _ = pool.step_sub_env(e_idx, _tree_to(dummy_act, device = pool.device), None)
                obs_list[e_idx] = e_obs
                for loc in range(cnt):
                    next_step_reset[off + loc] = False

        active_slots = [k for k in range(E) if exists(slot_job[k]) and not waiting_reset[k] and not next_step_reset[k]]
        if not active_slots:
            break

        num_active = len(active_slots)
        all_active = (num_active == E)
        positions = None if all_active else {k: i for i, k in enumerate(active_slots)}
        slot_local_ids = [slot_job[k][0] for k in active_slots]

        obs_batch = _gather_pool_obs(pool, obs_list, active_slots, all_active)
        hid_active = (hidden if all_active else _tree_index(hidden, torch.tensor(active_slots, dtype = torch.long))) if runner.has_hidden else None

        actions, next_hid, extras = runner.step(obs_batch, slot_local_ids, hid_active)
        if not exists(last_action_sample):
            last_action_sample = _tree_to(actions, detach = True)
        if runner.has_hidden:
            hidden = next_hid if all_active else _tree_update_slots(hidden, active_slots, next_hid)

        true_next_batch, rew_batch, term_batch, trunc_batch, step_len_t, step_succ_t, step_infos, step_has_succ = _step_pool(
            pool, obs_list, actions, active_slots, positions, all_active, dev,
            need_infos = (need_ep_transitions or exists(on_step)),
            next_step_reset = next_step_reset,
        )
        saw_success |= step_has_succ

        act_t_dev = None if all_active else torch.tensor(active_slots, dtype = torch.long, device = dev)
        act_steps_after = _accum_slot_stats(
            ep_returns, ep_lengths, ep_steps, ep_discounts, ep_success,
            rew_batch.detach(), step_len_t, step_succ_t,
            gamma = gamma, active_slots_t = act_t_dev, valid_dev = None,
        )

        raw_done_batch = term_batch | trunc_batch
        eff_trunc_batch = (trunc_batch | ((act_steps_after >= max_steps) & ~term_batch)) if exists(max_steps) else trunc_batch
        done_batch = term_batch | eff_trunc_batch
        total_transitions += num_active

        if exists(on_step):
            on_step(dict(
                obs = obs_batch, actions = actions, rewards = rew_batch, next_obs = true_next_batch,
                terminated = term_batch, truncated = eff_trunc_batch,
                member_ids = torch.tensor([member_ids[m] for m in slot_local_ids], dtype = torch.long, device = storage_device),
                env_ids = torch.full((num_active,), env_id, dtype = torch.long, device = storage_device),
                extras = extras, infos = step_infos,
            ))

        if need_ep_transitions:
            obs_sto = _tree_to(obs_batch, device = storage_device, detach = detach)
            act_sto = _tree_to(actions, device = storage_device, detach = detach)
            rew_sto = _tree_to(rew_batch, device = storage_device, detach = detach)
            nxt_sto = _tree_to(true_next_batch, device = storage_device, detach = detach)
            trm_sto = _tree_to(term_batch, device = storage_device, detach = True)
            trn_sto = _tree_to(eff_trunc_batch, device = storage_device, detach = True)
            ext_sto = {ek: _tree_to(ev, device = storage_device, detach = detach) for ek, ev in extras.items()}
            for pos_k, slot_k in enumerate(active_slots):
                buf = slot_bufs[slot_k]
                buf['obs'].append(_tree_index(obs_sto, pos_k))
                buf['actions'].append(_tree_index(act_sto, pos_k))
                buf['rewards'].append(rew_sto[pos_k])
                buf['next_obs'].append(_tree_index(nxt_sto, pos_k))
                buf['terminated'].append(trm_sto[pos_k])
                buf['truncated'].append(trn_sto[pos_k])
                for ek, ev in ext_sto.items():
                    buf['extras'].setdefault(ek, []).append(_tree_index(ev, pos_k))

        if not bool(done_batch.any()):
            continue

        done_positions = done_batch.nonzero(as_tuple = False).flatten().tolist()
        done_slots = [active_slots[p] for p in done_positions]
        done_pos_t = torch.tensor(done_positions, dtype = torch.long, device = dev)
        done_slots_t = torch.tensor(done_slots, dtype = torch.long, device = dev)
        done_rets_cpu = ep_returns[done_slots_t].detach().cpu().tolist()
        done_lens_cpu = ep_lengths[done_slots_t].detach().cpu().tolist()
        done_succ_cpu = ep_success[done_slots_t].detach().cpu().tolist() if saw_success else None
        done_raw_cpu = raw_done_batch[done_pos_t].detach().cpu().tolist()

        for j, pos_k in enumerate(done_positions):
            slot_k = done_slots[j]
            raw_done = bool(done_raw_cpu[j])
            loc_m, ep_idx = slot_job[slot_k]
            ep_ret, ep_len = float(done_rets_cpu[j]), int(done_lens_cpu[j])
            ep_succ = bool(done_succ_cpu[j]) if saw_success else None

            ep_obj = Episode(
                member_id = member_ids[loc_m], env_id = env_id, env_name = env_name,
                episode_index = ep_idx, return_ = ep_ret, length = ep_len,
                fitness = ep_ret, success = ep_succ,
                final_info = step_infos[pos_k] if need_ep_transitions else None,
            )

            stored_dict = None
            if need_ep_transitions:
                buf = slot_bufs[slot_k]
                ep_obs = _tree_stack(buf['obs'], dim = 0)
                ep_act = _tree_stack(buf['actions'], dim = 0)
                ep_rew = torch.stack(buf['rewards'], dim = 0)
                ep_nxt = _tree_stack(buf['next_obs'], dim = 0)
                ep_trm = torch.stack(buf['terminated'], dim = 0)
                ep_trn = torch.stack(buf['truncated'], dim = 0)
                ep_ext = {ek: _tree_stack(ev, dim = 0) for ek, ev in buf['extras'].items()}

                ep_obj.obs, ep_obj.actions, ep_obj.rewards, ep_obj.next_obs = ep_obs, ep_act, ep_rew, ep_nxt
                ep_obj.terminated, ep_obj.truncated, ep_obj.extras = ep_trm, ep_trn, ep_ext

                if store:
                    stored_dict = dict(
                        obs = ep_obs, actions = ep_act, rewards = ep_rew, next_obs = ep_nxt,
                        terminated = ep_trm, truncated = ep_trn, extras = ep_ext,
                    )
                _clear_slot_buf(buf)

            ep_fit = _compute_episode_fitness(ep_obj, fitness_fn)
            ep_obj.fitness = ep_fit
            if exists(on_episode):
                on_episode(ep_obj)

            if not store:
                ep_obj.obs = ep_obj.actions = ep_obj.rewards = ep_obj.next_obs = ep_obj.terminated = ep_obj.truncated = None
                ep_obj.extras = {}

            completed_fits[loc_m].append(ep_fit)
            finished_episodes.append((loc_m, ep_idx, ep_obj, stored_dict))

            # steal next job from pending queue

            if pending:
                next_job = pending.popleft()
                slot_job[slot_k] = next_job
                next_seed = mix_seed(seed, env_id, next_job[1]) if exists(seed) else None

                e_idx = pool.slot_to_env[slot_k]
                loc = slot_k - pool.env_slot_offsets[e_idx]
                env_autoreset, is_next_step = pool._autoresets[e_idx], pool._is_next_step[e_idx]
                if exists(next_seed) or (not env_autoreset) or (not raw_done) or is_next_step:
                    out = pool.reset_sub_env_slot(e_idx, loc, seed = next_seed)
                    if exists(out):
                        obs_list[e_idx] = out[0] if pool.env_slot_counts[e_idx] == 1 else write_slot_obs(obs_list[e_idx], out[0], loc)
                    elif is_next_step and raw_done:
                        next_step_reset[slot_k] = True
                    elif not (env_autoreset and raw_done):
                        waiting_reset[slot_k] = True
            else:
                slot_job[slot_k] = None

        if runner.has_hidden:
            hidden = _tree_reset_slots(hidden, done_slots_t, hidden_template)
        ep_returns[done_slots_t] = 0.
        ep_lengths[done_slots_t] = 0
        ep_steps[done_slots_t] = 0
        ep_discounts[done_slots_t] = 1.
        ep_success[done_slots_t] = False

    # deterministic ordering by (local_m, ep_idx) so per-member slices stay contiguous

    finished_episodes.sort(key = lambda item: (item[0], item[1]))
    fitness = _aggregate_member_fitness(P, completed_fits, [[] for _ in range(P)], agg, runner.device)

    ep_meta = [
        dict(
            member_id = ep.member_id, env_id = env_id, episode_index = ep.episode_index,
            return_ = ep.return_, length = ep.length, fitness = ep.fitness, success = ep.success,
            stored_steps = int(st['rewards'].shape[0]) if exists(st) else 0,
            final_info = ep.final_info,
        )
        for _, _, ep, st in finished_episodes
    ]

    obs_out = act_out = rew_out = next_out = term_out = trunc_out = mid_out = eid_out = epid_out = None
    extras_out: dict[str, Any] = {}
    seg_lens = seg_mids = seg_eids = None

    if store and finished_episodes:
        stored_list = [st for _, _, _, st in finished_episodes if exists(st)]
        obs_out = _tree_cat([s['obs'] for s in stored_list], dim = 0)
        act_out = _tree_cat([s['actions'] for s in stored_list], dim = 0)
        rew_out = torch.cat([s['rewards'] for s in stored_list], dim = 0)
        next_out = _tree_cat([s['next_obs'] for s in stored_list], dim = 0)
        term_out = torch.cat([s['terminated'] for s in stored_list], dim = 0)
        trunc_out = torch.cat([s['truncated'] for s in stored_list], dim = 0)
        extras_out = {k: _tree_cat([s['extras'][k] for s in stored_list], dim = 0) for k in stored_list[0]['extras']}

        s_lens = [int(s['rewards'].shape[0]) for s in stored_list]
        s_mids = [ep.member_id for _, _, ep, st in finished_episodes if exists(st)]
        seg_lens = torch.tensor(s_lens, dtype = torch.long, device = storage_device)
        seg_mids = torch.tensor(s_mids, dtype = torch.long, device = storage_device)
        seg_eids = torch.full((len(s_lens),), env_id, dtype = torch.long, device = storage_device)

        mid_out = torch.repeat_interleave(seg_mids, seg_lens)
        eid_out = torch.full((int(rew_out.shape[0]),), env_id, dtype = torch.long, device = storage_device)
        epid_out = torch.repeat_interleave(torch.arange(len(s_lens), dtype = torch.long, device = storage_device), seg_lens)

    return Rollout(
        fitness = fitness,
        members = member_ids,
        episode_returns = torch.tensor([ep.return_ for _, _, ep, _ in finished_episodes], dtype = torch.float32, device = runner.device),
        episode_lengths = torch.tensor([ep.length for _, _, ep, _ in finished_episodes], dtype = torch.long, device = runner.device),
        episode_member_ids = torch.tensor([ep.member_id for _, _, ep, _ in finished_episodes], dtype = torch.long, device = runner.device),
        episode_env_ids = torch.full((len(finished_episodes),), env_id, dtype = torch.long, device = runner.device),
        episode_fitness = torch.tensor([ep.fitness for _, _, ep, _ in finished_episodes], dtype = torch.float32, device = runner.device),
        completed_episodes = torch.tensor([len(c) for c in completed_fits], dtype = torch.long, device = runner.device),
        env_names = (env_name,),
        env_fitness = {env_name: fitness},
        num_steps = total_transitions,
        episode_success = torch.tensor([bool(ep.success) for _, _, ep, _ in finished_episodes], dtype = torch.bool, device = runner.device) if saw_success else None,
        obs = obs_out, actions = act_out, rewards = rew_out, next_obs = next_out,
        terminated = term_out, truncated = trunc_out,
        member_ids = mid_out, env_ids = eid_out, episode_ids = epid_out,
        extras = extras_out,
        _grid_shape = None,
        _segment_lengths = seg_lens, _segment_member_ids = seg_mids, _segment_env_ids = seg_eids,
        _episode_meta = ep_meta,
    )

# combining rollouts across waves or suite environments

def _cat_episode_success(parts: list[Rollout]) -> Tensor | None:
    if not any(exists(p.episode_success) for p in parts):
        return None
    return torch.cat([
        p.episode_success if exists(p.episode_success) else torch.zeros_like(p.episode_returns, dtype = torch.bool)
        for p in parts
    ])

def _cat_experience_parts(parts: list[Rollout], *, include_grid_mask: bool = False, strict: bool = True) -> dict[str, Any]:
    empty = dict(
        obs = None, actions = None, rewards = None, next_obs = None,
        terminated = None, truncated = None, member_ids = None, env_ids = None, episode_ids = None,
        extras = {}, grid_mask = None, seg_lens = None, seg_mids = None, seg_eids = None,
    )
    if not all(p.has_experience for p in parts):
        return empty

    def _concat():
        first = parts[0]
        common_extra = set(first.extras.keys())
        if not strict:
            for p in parts[1:]:
                common_extra &= set(p.extras.keys())

        ep_id_parts, offset = [], 0
        for p in parts:
            ep_id_parts.append(p.episode_ids + offset)
            offset += int(p._segment_lengths.numel()) if exists(p._segment_lengths) else 0

        grid_mask = None
        if include_grid_mask and any(exists(p._grid_mask) for p in parts):
            grid_mask = torch.cat([
                p._grid_mask if exists(p._grid_mask) else torch.ones_like(p.rewards, dtype = torch.bool)
                for p in parts
            ], dim = 0)

        has_segs = all(exists(p._segment_lengths) for p in parts)
        return dict(
            obs = _tree_cat([p.obs for p in parts], dim = 0),
            actions = _tree_cat([p.actions for p in parts], dim = 0),
            rewards = torch.cat([p.rewards for p in parts], dim = 0),
            next_obs = _tree_cat([p.next_obs for p in parts], dim = 0),
            terminated = torch.cat([p.terminated for p in parts], dim = 0),
            truncated = torch.cat([p.truncated for p in parts], dim = 0),
            member_ids = torch.cat([p.member_ids for p in parts], dim = 0),
            env_ids = torch.cat([p.env_ids for p in parts], dim = 0),
            episode_ids = torch.cat(ep_id_parts, dim = 0),
            extras = {k: _tree_cat([p.extras[k] for p in parts], dim = 0) for k in first.extras if k in common_extra},
            grid_mask = grid_mask,
            seg_lens = torch.cat([p._segment_lengths for p in parts], dim = 0) if has_segs else None,
            seg_mids = torch.cat([p._segment_member_ids for p in parts], dim = 0) if has_segs else None,
            seg_eids = torch.cat([p._segment_env_ids for p in parts], dim = 0) if has_segs else None,
        )

    if strict:
        return _concat()
    try:
        return _concat()
    except Exception:
        return empty

def _concat_member_rollouts(parts: list[Rollout], member_ids: tuple[int, ...], *, env_names: tuple[str, ...], grid_shape: tuple[int, ...] | None) -> Rollout:
    if len(parts) == 1:
        return parts[0]
    exp = _cat_experience_parts(parts, include_grid_mask = True, strict = True)
    fitness = torch.cat([p.fitness for p in parts], dim = 0)
    return Rollout(
        fitness = fitness,
        members = member_ids,
        episode_returns = torch.cat([p.episode_returns for p in parts], dim = 0),
        episode_lengths = torch.cat([p.episode_lengths for p in parts], dim = 0),
        episode_member_ids = torch.cat([p.episode_member_ids for p in parts], dim = 0),
        episode_env_ids = torch.cat([p.episode_env_ids for p in parts], dim = 0),
        episode_fitness = torch.cat([p.episode_fitness for p in parts], dim = 0),
        completed_episodes = torch.cat([p.completed_episodes for p in parts], dim = 0),
        env_names = env_names,
        env_fitness = {env_names[0]: fitness},
        num_steps = sum(p.num_steps for p in parts),
        episode_success = _cat_episode_success(parts),
        obs = exp['obs'], actions = exp['actions'], rewards = exp['rewards'], next_obs = exp['next_obs'],
        terminated = exp['terminated'], truncated = exp['truncated'],
        member_ids = exp['member_ids'], env_ids = exp['env_ids'], episode_ids = exp['episode_ids'],
        extras = exp['extras'],
        _grid_shape = grid_shape, _grid_mask = exp['grid_mask'],
        _segment_lengths = exp['seg_lens'], _segment_member_ids = exp['seg_mids'], _segment_env_ids = exp['seg_eids'],
    )

def _combine_suite_rollouts(named_rollouts: list[tuple[str, Rollout]], env_agg) -> Rollout:
    names = tuple(name for name, _ in named_rollouts)
    parts = [r for _, r in named_rollouts]
    exp = _cat_experience_parts(parts, include_grid_mask = False, strict = False)
    ep_meta = [m for p in parts for m in p._episode_meta] if all(exists(p._episode_meta) for p in parts) else None

    return Rollout(
        fitness = reduce_pop(torch.stack([r.fitness for r in parts], dim = 0), env_agg),
        members = parts[0].members,
        episode_returns = torch.cat([p.episode_returns for p in parts], dim = 0),
        episode_lengths = torch.cat([p.episode_lengths for p in parts], dim = 0),
        episode_member_ids = torch.cat([p.episode_member_ids for p in parts], dim = 0),
        episode_env_ids = torch.cat([p.episode_env_ids for p in parts], dim = 0),
        episode_fitness = torch.cat([p.episode_fitness for p in parts], dim = 0),
        completed_episodes = sum(p.completed_episodes for p in parts),
        env_names = names,
        env_fitness = {name: r.fitness for name, r in named_rollouts},
        num_steps = sum(p.num_steps for p in parts),
        episode_success = _cat_episode_success(parts),
        obs = exp['obs'], actions = exp['actions'], rewards = exp['rewards'], next_obs = exp['next_obs'],
        terminated = exp['terminated'], truncated = exp['truncated'],
        member_ids = exp['member_ids'], env_ids = exp['env_ids'], episode_ids = exp['episode_ids'],
        extras = exp['extras'],
        _grid_shape = None,
        _segment_lengths = exp['seg_lens'], _segment_member_ids = exp['seg_mids'], _segment_env_ids = exp['seg_eids'],
        _episode_meta = ep_meta,
    )

# distributed coordination helpers

def _dist_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

def _collective_device() -> torch.device:
    if dist.get_backend() == 'nccl' and torch.cuda.is_available():
        return torch.device(f'cuda:{torch.cuda.current_device()}')
    return torch.device('cpu')

def _all_reduce_tensor(t: Tensor, op = None) -> Tensor:
    buf = t.detach().to(_collective_device()).contiguous()
    dist.all_reduce(buf, op = default(op, dist.ReduceOp.SUM))
    return buf.to(t.device)

def _rollout_distributed(population: Population, pool: EnvPool, distributed, **kw) -> Rollout:
    world_size, rank = dist.get_world_size(), dist.get_rank()
    full_runner = _PolicyRunner(
        population, members = kw['members'], params = kw['params'], fn = kw['fn'], act = kw['act'],
        action_space = pool.action_space, deterministic = kw['deterministic'],
        use_vmap = kw['vmap'], has_hidden = bool(exists(kw['init_hidden']) and kw['init_hidden'] is not False),
    )

    if distributed == 'auto':
        dist_mode = 'shard' if full_runner.num_members >= world_size else 'replicate'
    elif distributed in ('shard', 'replicate'):
        dist_mode = distributed
    else:
        raise ValueError(f"distributed must be 'auto', 'shard', 'replicate', or False, got {distributed!r}")

    if dist_mode == 'replicate':
        rank_seed = mix_seed(kw['seed'], rank + 1) if exists(kw['seed']) else None
        local_res = rollout(population, pool, **{**kw, 'seed': rank_seed, 'eval_mode': False, 'distributed': False})
        local_res.fitness = _all_reduce_tensor(local_res.fitness) / world_size
        local_res.env_fitness = {n: _all_reduce_tensor(t) / world_size for n, t in local_res.env_fitness.items()}
        local_res.completed_episodes = _all_reduce_tensor(local_res.completed_episodes)
        return local_res

    all_members = full_runner.member_ids
    local_positions = list(range(rank, len(all_members), world_size))
    local_members = [all_members[i] for i in local_positions]
    params = kw['params']

    if not local_members:
        local_res = None
    else:
        if is_tensor(params) and params.ndim == 2:
            local_params = params[local_positions]
        elif isinstance(params, Mapping):
            local_params = {k: v[local_positions] for k, v in params.items()}
        elif isinstance(params, PopulationParameters) and params.is_population:
            local_params = params.sliced(local_positions, functional = params.is_functional)
        else:
            local_params = params

        local_res = rollout(
            population, pool,
            **{**kw, 'members': None if exists(local_params) else local_members, 'params': local_params, 'eval_mode': False, 'distributed': False},
        )

    dev = full_runner.device
    env_names = pool.env_names
    full_fit = torch.zeros(len(all_members), dtype = torch.float32, device = dev)
    full_completed = torch.zeros(len(all_members), dtype = torch.long, device = dev)
    full_env_fit = {n: torch.zeros(len(all_members), dtype = torch.float32, device = dev) for n in env_names}

    if exists(local_res):
        pos_t = torch.tensor(local_positions, dtype = torch.long, device = dev)
        full_fit[pos_t] = local_res.fitness
        full_completed[pos_t] = local_res.completed_episodes
        for n in env_names:
            if n in local_res.env_fitness:
                full_env_fit[n][pos_t] = local_res.env_fitness[n]

    full_fit = _all_reduce_tensor(full_fit)
    full_completed = _all_reduce_tensor(full_completed)
    full_env_fit = {n: _all_reduce_tensor(t) for n, t in full_env_fit.items()}

    if exists(local_res):
        local_res.fitness = full_fit
        local_res.members = all_members
        local_res.completed_episodes = full_completed
        local_res.env_fitness = full_env_fit
        return local_res

    empty_f = torch.zeros(0, dtype = torch.float32, device = dev)
    empty_l = torch.zeros(0, dtype = torch.long, device = dev)
    return Rollout(
        fitness = full_fit, members = all_members,
        episode_returns = empty_f, episode_lengths = empty_l,
        episode_member_ids = empty_l, episode_env_ids = empty_l,
        episode_fitness = empty_f, completed_episodes = full_completed,
        env_names = env_names, env_fitness = full_env_fit, num_steps = 0,
    )

# public rollout entry point

def rollout(
    population: Population,
    env,
    *,
    episodes: int | Literal['auto'] | None = None,
    steps: int | None = None,
    max_steps: int | None = None,
    num_envs: int | None = None,
    vec: Literal['auto', 'mp', 'sync'] = 'auto',
    members = None,
    params: PopulationParameters | Mapping[str, Tensor] | Tensor | None = None,
    fn: str | Callable | None = None,
    act: Callable | None = None,
    init_hidden = None,
    deterministic: bool = False,
    seed: int | None = None,
    reset: bool | None = None,
    gamma: float = 1.,
    agg = 'mean',
    env_agg = 'mean',
    fitness_fn: Literal['return', 'length', 'success'] | Callable[[Episode], float | Tensor] | None = None,
    store: bool | str | torch.device = True,
    storage_device: str | torch.device | None = None,
    on_step: Callable[[dict], None] | None = None,
    on_episode: Callable[[Episode], None] | None = None,
    no_grad: bool = True,
    eval_mode: bool = True,
    vmap: bool = True,
    distributed: Literal['auto', 'shard', 'replicate'] | bool = 'auto',
    env_kwargs: Mapping[str, Any] | None = None,
) -> Rollout:
    if exists(episodes) and exists(steps):
        raise ValueError('specify either `episodes` or `steps`, not both')
    if not exists(episodes) and not exists(steps):
        episodes = 1

    if isinstance(store, (str, torch.device)):
        store_exp, storage_device = True, torch.device(store)
    else:
        store_exp = bool(store)

    owns_pool = not isinstance(env, EnvPool)
    pool = env if not owns_pool else EnvPool(
        env, num_envs = num_envs, vec = vec, seed = default(seed, 0),
        **(dict(env_kwargs) if exists(env_kwargs) else {}),
    )

    was_training = population.training
    if eval_mode:
        population.eval()

    try:
        if distributed is not False and _dist_active():
            return _rollout_distributed(
                population, pool, distributed,
                episodes = episodes, steps = steps, max_steps = max_steps,
                members = members, params = params, fn = fn, act = act,
                init_hidden = init_hidden, deterministic = deterministic,
                seed = seed, reset = reset, gamma = gamma, agg = agg,
                env_agg = env_agg, fitness_fn = fitness_fn, store = store_exp,
                storage_device = storage_device, on_step = on_step,
                on_episode = on_episode, no_grad = no_grad, vmap = vmap,
            )

        has_hidden = bool(exists(init_hidden) and init_hidden is not False)

        def _run_pool(sub_pool: EnvPool, env_id: int, env_name: str, sub_seed: int | None) -> Rollout:
            runner = _PolicyRunner(
                population, members = members, params = params, fn = fn, act = act,
                action_space = sub_pool.action_space, deterministic = deterministic,
                use_vmap = vmap, has_hidden = has_hidden,
            )
            s_dev = torch.device(storage_device) if exists(storage_device) else runner.device
            if exists(steps):
                return _rollout_steps(
                    sub_pool, runner,
                    steps = steps, env_id = env_id, env_name = env_name,
                    seed = sub_seed, reset = default(reset, False),
                    gamma = gamma, agg = agg, fitness_fn = fitness_fn,
                    init_hidden = init_hidden, store = store_exp,
                    storage_device = s_dev, detach = no_grad,
                    on_step = on_step, on_episode = on_episode,
                )
            n_ep = max(1, sub_pool.num_envs // runner.num_members) if episodes == 'auto' else int(episodes)
            return _rollout_episodes(
                sub_pool, runner,
                num_episodes = n_ep, max_steps = max_steps,
                env_id = env_id, env_name = env_name,
                seed = sub_seed, gamma = gamma, agg = agg, fitness_fn = fitness_fn,
                init_hidden = init_hidden, store = store_exp,
                storage_device = s_dev, detach = no_grad,
                on_step = on_step, on_episode = on_episode,
            )

        with (torch.no_grad() if no_grad else nullcontext()):
            if pool.is_suite:
                named_results = [
                    (name, _run_pool(sub_pool, env_idx, name, mix_seed(seed, env_idx) if exists(seed) else None))
                    for env_idx, (name, sub_pool) in enumerate(pool.suites.items())
                ]
                return _combine_suite_rollouts(named_results, env_agg = env_agg)
            return _run_pool(pool, 0, 'env', seed)
    finally:
        if eval_mode:
            population.train(was_training)
        if owns_pool:
            pool.close()
