"""Pair- and triangle-budget batch sampler."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from torch.utils.data import Sampler

DEFAULT_MAX_ATOMS = 192
# Same padded pair count as batch=8 at N=96. At N=192 this permits batch=2;
# at N=64 it permits batch=18. Tune this once with a GPU memory probe.
DEFAULT_PAIR_BUDGET = 8 * 96**2


class TMCBEBudgetBatchSampler(Sampler[list[int]]):
    """Sortish dynamic batches constrained by dense pair/triangle cost.

    A proposed batch with ``B`` items and maximum length ``N`` is accepted when
    ``B*N**2 <= pair_budget`` and, if supplied,
    ``B*N**3 <= triangle_budget``. Samples are shuffled in large pools, sorted
    within each pool, greedily packed, then the completed batches are shuffled.
    This preserves stochastic training while keeping padding waste small.
    """

    def __init__(
        self,
        atom_counts: Sequence[int],
        *,
        pair_budget: int = DEFAULT_PAIR_BUDGET,
        triangle_budget: int | None = None,
        max_complexes: int = 32,
        max_atoms: int = DEFAULT_MAX_ATOMS,
        bucket_size: int = 512,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
        drop_distributed_tail: bool = True,
    ):
        super().__init__()
        self.atom_counts = tuple(int(n) for n in atom_counts)
        if not self.atom_counts:
            raise ValueError("atom_counts cannot be empty")
        if min(self.atom_counts) < 1 or max(self.atom_counts) > max_atoms:
            raise ValueError(f"atom counts must lie in [1,{max_atoms}]")
        self.pair_budget = int(pair_budget)
        self.triangle_budget = None if triangle_budget is None else int(triangle_budget)
        self.max_complexes = int(max_complexes)
        self.bucket_size = int(bucket_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.drop_distributed_tail = bool(drop_distributed_tail)
        self.epoch = 0
        if min(self.pair_budget, self.max_complexes, self.bucket_size) < 1:
            raise ValueError("budgets and batch limits must be positive")
        if self.num_replicas < 1 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("rank must lie in [0,num_replicas)")
        largest = max(self.atom_counts)
        if largest**2 > self.pair_budget:
            raise ValueError("pair_budget cannot fit the largest complex")
        if self.triangle_budget is not None and largest**3 > self.triangle_budget:
            raise ValueError("triangle_budget cannot fit the largest complex")

    def set_epoch(self, epoch: int) -> None:
        """Set deterministic shuffle epoch, matching DistributedSampler style."""
        self.epoch = int(epoch)

    def _fits(self, batch_size: int, padded_atoms: int) -> bool:
        if batch_size > self.max_complexes:
            return False
        if batch_size * padded_atoms**2 > self.pair_budget:
            return False
        return self.triangle_budget is None or batch_size * padded_atoms**3 <= self.triangle_budget

    def _capacity(self, padded_atoms: int) -> int:
        capacity = min(self.max_complexes, self.pair_budget // padded_atoms**2)
        if self.triangle_budget is not None:
            capacity = min(capacity, self.triangle_budget // padded_atoms**3)
        return max(int(capacity), 1)

    def _make_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.atom_counts)))
        if self.shuffle:
            rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.bucket_size):
            pool = indices[start : start + self.bucket_size]
            pool.sort(key=self.atom_counts.__getitem__)
            current: list[int] = []
            current_max = 0
            for index in pool:
                proposed_max = max(current_max, self.atom_counts[index])
                if current and not self._fits(len(current) + 1, proposed_max):
                    batches.append(current)
                    current, current_max = [], 0
                current.append(index)
                current_max = max(current_max, self.atom_counts[index])
            if current and (not self.drop_last or len(current) >= self._capacity(current_max)):
                batches.append(current)
        if self.shuffle:
            rng.shuffle(batches)
        if self.num_replicas > 1:
            remainder = len(batches) % self.num_replicas
            if remainder:
                if self.drop_distributed_tail:
                    batches = batches[:-remainder]
                else:
                    batches.extend(batches[: self.num_replicas - remainder])
            batches = batches[self.rank :: self.num_replicas]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._make_batches()

    def __len__(self) -> int:
        return len(self._make_batches())
