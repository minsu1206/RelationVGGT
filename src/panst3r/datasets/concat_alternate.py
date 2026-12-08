from __future__ import annotations

import math
from bisect import bisect_right
from functools import reduce
from typing import Any, Iterator, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset


__all__ = ["ConcatAlternateDataset", "AlternatingBatchSampler"]


def _gcd_list(values: Sequence[int]) -> int:
    if not values:
        return 1
    return reduce(math.gcd, values)


def _spread_ratios(ratios: Sequence[int]) -> list[int]:
    """
    Largest-remainder interleave of `len(ratios)` children with the given
    target counts per cycle. Returns a list of length `sum(ratios)` whose
    entries are child indices, distributed as evenly as possible.

      ratios=[1,2] -> [0, 1, 1]
      ratios=[2,1] -> [0, 1, 0]
      ratios=[5,3] -> [0, 1, 0, 1, 0, 0, 1, 0]
      ratios=[3,5] -> [1, 0, 1, 1, 0, 1, 1, 0]

    At each step we pick the child with the largest remaining
    "deficit fraction" (target_c - emitted_c) / target_c. Ties are broken
    by lower child index for determinism.
    """
    total = sum(ratios)
    if total <= 0:
        return []
    out: list[int] = []
    counts = [0] * len(ratios)
    for _ in range(total):
        best_c = -1
        best_score = -1.0
        for c, target in enumerate(ratios):
            if target <= 0:
                continue
            score = (target - counts[c]) / target
            if score > best_score:
                best_score = score
                best_c = c
        out.append(best_c)
        counts[best_c] += 1
    return out


def _merge_predicate_state(children: Sequence[Any]) -> dict[str, Any]:
    """Build a merged predicate vocab/embed table across children and mutate
    each child so its samples emit merged-space indices.

    Children are expected to expose:
      - predicate_vocab: list[str]
      - predicates_idx: dict[str, int]
      - predicate_embeds: dict[str, np.ndarray]
      - n_max_verbs_for_pair: int
      - predicate_dim: int
      - bert_model (with .encode(str) -> array-like)
      - _to_1d_float32(array) -> np.ndarray
    """
    if not children:
        raise ValueError("ConcatAlternateDataset requires at least one child dataset.")

    merged_vocab = sorted({p for c in children for p in c.predicate_vocab})
    merged_idx = {p: i for i, p in enumerate(merged_vocab)}

    merged_embeds: dict[str, np.ndarray] = {}
    for c in children:
        for p, e in c.predicate_embeds.items():
            merged_embeds.setdefault(p, e)

    bert = children[0].bert_model
    for p in merged_vocab:
        if p not in merged_embeds:
            merged_embeds[p] = children[0]._to_1d_float32(bert.encode(p))

    merged_nmax = max(int(c.n_max_verbs_for_pair) for c in children)

    dims = {int(c.predicate_dim) for c in children}
    if len(dims) != 1:
        raise ValueError(f"predicate_dim mismatch across children: {dims}")

    for c in children:
        c.predicate_vocab = list(merged_vocab)
        c.predicates_idx = dict(merged_idx)
        c.predicate_embeds = dict(merged_embeds)
        c.n_max_verbs_for_pair = merged_nmax

    return {
        "vocab": merged_vocab,
        "idx": merged_idx,
        "embeds": merged_embeds,
        "nmax": merged_nmax,
    }


class ConcatAlternateDataset(Dataset):
    """
    A ConcatDataset variant whose batches are drawn from one child at a time
    by `AlternatingBatchSampler`. Routing via __getitem__ uses standard
    cumulative-size offsets so the DataLoader can index into either child
    using global indices.

    Children's predicate vocabularies are merged in place at construction so
    that emitted `predicate_indices_batch` values lie in the merged index
    space. The merged attributes are also exposed on this wrapper for the
    trainer to read.
    """

    def __init__(
        self,
        datasets: Sequence[Dataset],
        ratios: Optional[Union[Sequence[int], str]] = None,
    ):
        if len(datasets) == 0:
            raise ValueError("ConcatAlternateDataset requires at least one dataset.")
        self.datasets = list(datasets)

        # Resolve ratios.
        if ratios is None or (isinstance(ratios, str) and ratios.lower() == "auto"):
            lens = [len(d) for d in self.datasets]
            if any(L <= 0 for L in lens):
                raise ValueError(f"All children must be non-empty; got lengths {lens}")
            self.ratios = [1] * len(self.datasets)
        else:
            ratios_list = list(ratios)
            if len(ratios_list) != len(self.datasets):
                raise ValueError(
                    f"ratios length {len(ratios_list)} != num children {len(self.datasets)}"
                )
            if any(int(r) <= 0 for r in ratios_list):
                raise ValueError(f"ratios must be positive ints; got {ratios_list}")
            self.ratios = [int(r) for r in ratios_list]

        # Pin ScanNetppRelationMV -> slot 0, ADE20KRelationSingle -> slot 1
        # regardless of the order in which the config concatenated children.
        _CANONICAL_ORDER = ("ScanNetppRelationMV", "ADE20KRelationSingle")

        def _canon_key(d: Any, fallback: int) -> int:
            name = type(d).__name__
            if name in _CANONICAL_ORDER:
                return _CANONICAL_ORDER.index(name)
            return len(_CANONICAL_ORDER) + fallback

        order = sorted(
            range(len(self.datasets)),
            key=lambda i: _canon_key(self.datasets[i], i),
        )
        # Reorder datasets only; self.ratios stays as written in the config so
        # that ratios[0] always weights ScanNetpp and ratios[1] always weights
        # ADE20K, regardless of the input dataset order.
        
        self.datasets = [self.datasets[i] for i in order]
        print(f"[ConcatAlternate] order={[type(d).__name__ for d in self.datasets]} ratios={self.ratios}")
        
        # Cumulative sizes for global-index routing.
        sizes: list[int] = []
        total = 0
        for d in self.datasets:
            total += len(d)
            sizes.append(total)
        self.cumulative_sizes = sizes

        # Merge predicate state and mutate children.
        merged = _merge_predicate_state(self.datasets)
        self.predicate_vocab = merged["vocab"]
        self.predicates_idx = merged["idx"]
        self.predicate_embeds = merged["embeds"]
        self.n_max_verbs_for_pair = merged["nmax"]
        self.predicate_dim = int(self.datasets[0].predicate_dim)
        self.noun_dim = int(getattr(self.datasets[0], "noun_dim", self.predicate_dim))
        self.none_embed = self.datasets[0].none_embed
        # Best-effort propagation of the negative canonical embeds.
        if hasattr(self.datasets[0], "negative_canonicals"):
            self.negative_canonicals = self.datasets[0].negative_canonicals
        if hasattr(self.datasets[0], "canonical_phrases"):
            self.canonical_phrases = self.datasets[0].canonical_phrases

    @property
    def child_offsets(self) -> list[int]:
        return [0] + self.cumulative_sizes[:-1]

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        c = bisect_right(self.cumulative_sizes, idx)
        if c >= len(self.datasets):
            raise IndexError(idx)
        local = idx - (self.cumulative_sizes[c - 1] if c > 0 else 0)
        return self.datasets[c][local]

    # Convenience for the trainer's resample hook.
    def resample(self, epoch: int) -> None:
        for d in self.datasets:
            if hasattr(d, "resample"):
                d.resample(epoch)


class AlternatingBatchSampler:
    """
    DDP-aware batch sampler that yields whole batches from one child at a time,
    interleaving children within each cycle using a largest-remainder spread
    (NOT consecutive blocks). One cycle = sum(ratios) batches; per cycle each
    child c contributes ratios[c] batches, but they are distributed as evenly
    as possible across the cycle (see `_spread_ratios`). Each batch's indices
    are global (child_offset + child_local_idx) so the DataLoader can index
    into the `ConcatAlternateDataset` directly. Each child uses its own batch
    size so every batch carries the same number of view-samples.

    Per-rank slicing and per-epoch shuffling are owned here; this replaces
    both `DistributedSampler` and the default `BatchSampler` in DataLoader.
    """

    def __init__(
        self,
        child_lengths: Sequence[int],
        child_offsets: Sequence[int],
        ratios: Sequence[int],
        per_child_batch_sizes: Sequence[int],
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ):
        self.child_lengths = [int(L) for L in child_lengths]
        self.child_offsets = [int(o) for o in child_offsets]
        self.ratios = [int(r) for r in ratios]
        self.per_child_batch_sizes = [max(1, int(b)) for b in per_child_batch_sizes]
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        n = len(self.child_lengths)
        if not (n == len(self.child_offsets) == len(self.ratios) == len(self.per_child_batch_sizes)):
            raise ValueError(
                "child_lengths/child_offsets/ratios/per_child_batch_sizes must have the same length."
            )
        if any(r <= 0 for r in self.ratios):
            raise ValueError(f"ratios must be positive; got {self.ratios}")
        if any(L <= 0 for L in self.child_lengths):
            raise ValueError(f"child_lengths must be positive; got {self.child_lengths}")

        self._per_rank_lens: list[int] = []
        for L in self.child_lengths:
            if self.drop_last:
                rl = L // self.num_replicas
            else:
                rl = math.ceil(L / self.num_replicas)
            if rl <= 0:
                # Fall back to at least one item per rank to avoid pathological 0-length children.
                rl = 1
            self._per_rank_lens.append(rl)

        self._per_rank_bcounts: list[int] = []
        for rl, bs in zip(self._per_rank_lens, self.per_child_batch_sizes):
            if self.drop_last:
                self._per_rank_bcounts.append(max(1, rl // bs))
            else:
                self._per_rank_bcounts.append(max(1, math.ceil(rl / bs)))

        self._cycles = max(
            math.ceil(b / r) for b, r in zip(self._per_rank_bcounts, self.ratios)
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_rank_indices(self, child_idx: int) -> list[int]:
        L = self.child_lengths[child_idx]
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch * 31 + child_idx * 9973)
        if self.shuffle:
            perm = torch.randperm(L, generator=gen).tolist()
        else:
            perm = list(range(L))

        rl = self._per_rank_lens[child_idx]
        total_needed = rl * self.num_replicas
        if total_needed > L:
            # Pad by repeating from the start (deterministic across ranks).
            if L == 0:
                perm = [0] * total_needed
            else:
                while len(perm) < total_needed:
                    perm = perm + perm[: (total_needed - len(perm))]
                perm = perm[:total_needed]
        elif total_needed < L:
            perm = perm[:total_needed]

        rank_perm = perm[self.rank :: self.num_replicas]
        # Length should be exactly rl after the slice.
        if len(rank_perm) != rl:
            # Defensive: pad/truncate again.
            if len(rank_perm) < rl:
                rank_perm = rank_perm + rank_perm[: (rl - len(rank_perm))]
            else:
                rank_perm = rank_perm[:rl]
        return rank_perm

    def __iter__(self) -> Iterator[list[int]]:
        rank_lists = [self._build_rank_indices(c) for c in range(len(self.child_lengths))]
        rank_batches: list[list[list[int]]] = []
        for c, lst in enumerate(rank_lists):
            B = self.per_child_batch_sizes[c]
            if self.drop_last:
                bs = [lst[i : i + B] for i in range(0, len(lst) - B + 1, B)]
            else:
                bs = [lst[i : i + B] for i in range(0, len(lst), B)]
            if not bs:
                # Defensive: ensure at least one batch per child.
                bs = [lst[:B] if lst else [0]]
            rank_batches.append(bs)

        # Interleave children within each cycle (NOT consecutive blocks).
        spread = _spread_ratios(self.ratios)

        # Per-child rotating pointer; advances every time that child appears in the spread.
        child_pos = [0] * len(self.ratios)
        for _ in range(self._cycles):
            for c in spread:
                bcount = len(rank_batches[c])
                pos = child_pos[c] % bcount  # cycle the shorter child if exhausted
                child_pos[c] += 1
                local_batch = rank_batches[c][pos]
                offset = self.child_offsets[c]
                yield [offset + i for i in local_batch]

    def __len__(self) -> int:
        return self._cycles * sum(self.ratios)
