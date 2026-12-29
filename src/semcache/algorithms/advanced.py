from __future__ import annotations

from collections import OrderedDict

import numpy as np

from semcache.types import CacheDecision
from .base import CachePolicy
from .registry import register_policy


@register_policy("gdsf")
class GDSFSemanticCache(CachePolicy):
    """
    GreedyDual-Size-Frequency (GDSF) semantic cache.
    Ranks cached arms by `age + freq * cost`, combining cost-awareness
    (like CLCB-SC-LS) with natural drift adaptation via the moving `age` clock.
    """

    def __init__(self, dist_matrix: np.ndarray, k: int, threshold: float = 0.25):
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.threshold = threshold
        self.cache: dict[int, float] = {}  # arm -> priority H
        self.freq: dict[int, int] = {}
        self.cost_est: dict[int, float] = {}
        self._age: float = 0.0
        self.last_matched_idx: int | None = None

    def active_arms(self) -> set[int]:
        return set(self.cache.keys())

    def _priority(self, arm: int) -> float:
        return self._age + self.freq.get(arm, 1) * self.cost_est.get(arm, 0.5)

    def decide(self, arm: int) -> CacheDecision:
        if self.cache:
            keys = list(self.cache.keys())
            dists = self.dist_matrix[arm, keys]
            best_pos = int(np.argmin(dists))
            min_d = float(dists[best_pos])
            if min_d <= self.threshold:
                hit_q = keys[best_pos]
                self.last_matched_idx = hit_q
                return CacheDecision(action="cache", mismatch_cost=min_d, matched_arm=hit_q)
        self.last_matched_idx = None
        return CacheDecision(action="llm", mismatch_cost=0.0, matched_arm=None)

    def observe(
        self,
        arm: int,
        observed_cost: float | None,
        arm_costs: np.ndarray | None = None,
        available_arms: set[int] | None = None,
    ) -> float:
        if observed_cost is None:
            if self.last_matched_idx is not None and self.last_matched_idx in self.cache:
                hit_q = self.last_matched_idx
                self.freq[hit_q] = self.freq.get(hit_q, 0) + 1
                self.cache[hit_q] = self._priority(hit_q)
            return 0.0

        self.freq[arm] = self.freq.get(arm, 0) + 1
        prev = self.cost_est.get(arm)
        self.cost_est[arm] = observed_cost if prev is None else (0.7 * prev + 0.3 * observed_cost)

        if arm in self.cache:
            self.cache[arm] = self._priority(arm)
            return 0.0

        if len(self.cache) >= self.k:
            victim = min(self.cache, key=lambda x: self.cache[x])
            self._age = self.cache[victim]
            del self.cache[victim]
        self.cache[arm] = self._priority(arm)
        self.num_switches += 1
        return float(arm_costs[arm]) if arm_costs is not None else float(observed_cost)


@register_policy("slru")
class SLRUSemanticCache(CachePolicy):
    """
    Segmented LRU (SLRU) semantic cache.
    Splits capacity into a probationary segment (new arrivals) and a protected
    segment (proven repeat hits), resisting both one-hit wonders and traffic drift.
    """

    def __init__(
        self,
        dist_matrix: np.ndarray,
        k: int,
        threshold: float = 0.25,
        protected_ratio: float = 0.8,
    ):
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.threshold = threshold
        self.protected_cap = max(1, int(k * protected_ratio)) if k > 1 else 1
        self.probationary: OrderedDict[int, None] = OrderedDict()
        self.protected: OrderedDict[int, None] = OrderedDict()
        self.last_matched_idx: int | None = None

    def active_arms(self) -> set[int]:
        return set(self.probationary.keys()) | set(self.protected.keys())

    def decide(self, arm: int) -> CacheDecision:
        keys = list(self.probationary.keys()) + list(self.protected.keys())
        if keys:
            dists = self.dist_matrix[arm, keys]
            best_pos = int(np.argmin(dists))
            min_d = float(dists[best_pos])
            if min_d <= self.threshold:
                hit_q = keys[best_pos]
                self.last_matched_idx = hit_q
                return CacheDecision(action="cache", mismatch_cost=min_d, matched_arm=hit_q)
        self.last_matched_idx = None
        return CacheDecision(action="llm", mismatch_cost=0.0, matched_arm=None)

    def observe(
        self,
        arm: int,
        observed_cost: float | None,
        arm_costs: np.ndarray | None = None,
        available_arms: set[int] | None = None,
    ) -> float:
        if observed_cost is None:
            hit_q = self.last_matched_idx
            if hit_q is None:
                return 0.0
            if hit_q in self.protected:
                self.protected.move_to_end(hit_q)
            elif hit_q in self.probationary:
                del self.probationary[hit_q]
                if len(self.protected) >= self.protected_cap:
                    demoted, _ = self.protected.popitem(last=False)
                    self.probationary[demoted] = None
                self.protected[hit_q] = None
            return 0.0

        if arm in self.protected:
            self.protected.move_to_end(arm)
            return 0.0
        if arm in self.probationary:
            del self.probationary[arm]
            if len(self.protected) >= self.protected_cap:
                demoted, _ = self.protected.popitem(last=False)
                self.probationary[demoted] = None
            self.protected[arm] = None
            return 0.0

        while len(self.probationary) + len(self.protected) >= self.k:
            if self.probationary:
                self.probationary.popitem(last=False)
            elif self.protected:
                self.protected.popitem(last=False)
            else:
                break
        self.probationary[arm] = None
        self.num_switches += 1
        return float(arm_costs[arm]) if arm_costs is not None else float(observed_cost)


@register_policy("exact")
class ExactOnlyCache(CachePolicy):
    """
    Exact-arm baseline floor (LRU eviction, distance cutoff = 0.0).
    Useful in the Shadow Arena to measure how much extra savings semantic
    matching achieves above plain exact-match caching.
    """

    def __init__(self, dist_matrix: np.ndarray, k: int, threshold: float = 0.0):
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.threshold = 0.0
        self.cache: OrderedDict[int, None] = OrderedDict()
        self.last_matched_idx: int | None = None

    def active_arms(self) -> set[int]:
        return set(self.cache.keys())

    def decide(self, arm: int) -> CacheDecision:
        if arm in self.cache:
            self.last_matched_idx = arm
            return CacheDecision(action="cache", mismatch_cost=0.0, matched_arm=arm)
        self.last_matched_idx = None
        return CacheDecision(action="llm", mismatch_cost=0.0, matched_arm=None)

    def observe(
        self,
        arm: int,
        observed_cost: float | None,
        arm_costs: np.ndarray | None = None,
        available_arms: set[int] | None = None,
    ) -> float:
        if observed_cost is None:
            if self.last_matched_idx is not None and self.last_matched_idx in self.cache:
                self.cache.move_to_end(self.last_matched_idx)
            return 0.0
        if arm in self.cache:
            self.cache.move_to_end(arm)
            return 0.0
        if len(self.cache) >= self.k:
            self.cache.popitem(last=False)
        self.cache[arm] = None
        self.num_switches += 1
        return float(arm_costs[arm]) if arm_costs is not None else float(observed_cost)
