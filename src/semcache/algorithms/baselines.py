from __future__ import annotations

from collections import OrderedDict

import numpy as np

from semcache.types import CacheDecision
from .base import CachePolicy
from .registry import register_policy


@register_policy("naive")
class NaiveThresholdSemanticCache(CachePolicy):
    """
    Fixed-threshold semantic cache (static distance cutoff `threshold`).
    Inserts missed queries up to capacity `k` using FIFO eviction.
    """

    def __init__(self, dist_matrix: np.ndarray, k: int, threshold: float = 0.25):
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.threshold = threshold
        self.cache: list[int] = []
        self.last_matched_idx: int | None = None

    def active_arms(self) -> set[int]:
        return set(self.cache)

    def decide(self, arm: int) -> CacheDecision:
        if self.cache:
            dists = self.dist_matrix[arm, self.cache]
            best_pos = int(np.argmin(dists))
            min_d = float(dists[best_pos])
            if min_d <= self.threshold:
                self.last_matched_idx = self.cache[best_pos]
                return CacheDecision(action="cache", mismatch_cost=min_d, matched_arm=self.last_matched_idx)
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
            return 0.0
        if arm not in self.cache:
            if len(self.cache) >= self.k:
                self.cache.pop(0)
            self.cache.append(arm)
            self.num_switches += 1
            return float(arm_costs[arm]) if arm_costs is not None else float(observed_cost)
        return 0.0

    def step(
        self,
        q_idx: int,
        obs_cost: float,
        switch_cost: float | None = None,
    ) -> tuple[str, float, float]:
        """Backwards-compatible single-call API: (action, mismatch_cost, switch_cost)."""
        d = self.decide(q_idx)
        if d.action == "cache":
            return "cache", d.mismatch_cost, 0.0
        s_val = obs_cost if switch_cost is None else float(switch_cost)
        s_cost = self.observe(q_idx, obs_cost, arm_costs=None)
        return "llm", 0.0, (s_val if s_cost > 0 else 0.0)


@register_policy("lru")
class LRUSemanticCache(CachePolicy):
    """Semantic cache with fixed distance cutoff and LRU eviction."""

    def __init__(self, dist_matrix: np.ndarray, k: int, threshold: float = 0.25):
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.threshold = threshold
        self.cache: OrderedDict[int, None] = OrderedDict()
        self.last_matched_idx: int | None = None

    def active_arms(self) -> set[int]:
        return set(self.cache.keys())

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

    def step(
        self,
        q_idx: int,
        obs_cost: float,
        switch_cost: float | None = None,
    ) -> tuple[str, float, float]:
        d = self.decide(q_idx)
        if d.action == "cache":
            self.observe(q_idx, None)
            return "cache", d.mismatch_cost, 0.0
        s_val = obs_cost if switch_cost is None else float(switch_cost)
        s_cost = self.observe(q_idx, obs_cost, arm_costs=None)
        return "llm", 0.0, (s_val if s_cost > 0 else 0.0)


@register_policy("lfu")
class LFUSemanticCache(CachePolicy):
    """
    Semantic cache with fixed distance cutoff and LFU eviction.
    Tracks global arrival frequency so Zipf-hot items stay pinned in cache.
    """

    def __init__(self, dist_matrix: np.ndarray, k: int, threshold: float = 0.25):
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.threshold = threshold
        self.cache: list[int] = []
        self.freq: dict[int, int] = {}
        self.last_seen: dict[int, int] = {}
        self._step = 0
        self.last_matched_idx: int | None = None

    def active_arms(self) -> set[int]:
        return set(self.cache)

    def decide(self, arm: int) -> CacheDecision:
        self._step += 1
        self.freq[arm] = self.freq.get(arm, 0) + 1
        self.last_seen[arm] = self._step

        if self.cache:
            dists = self.dist_matrix[arm, self.cache]
            best_pos = int(np.argmin(dists))
            min_d = float(dists[best_pos])
            if min_d <= self.threshold:
                hit_q = self.cache[best_pos]
                self.last_seen[hit_q] = self._step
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
            return 0.0
        if arm not in self.cache:
            if len(self.cache) >= self.k:
                victim = min(self.cache, key=lambda x: (self.freq.get(x, 0), self.last_seen.get(x, 0)))
                self.cache.remove(victim)
            self.cache.append(arm)
            self.num_switches += 1
            return float(arm_costs[arm]) if arm_costs is not None else float(observed_cost)
        return 0.0

    def step(
        self,
        q_idx: int,
        obs_cost: float,
        switch_cost: float | None = None,
    ) -> tuple[str, float, float]:
        d = self.decide(q_idx)
        if d.action == "cache":
            return "cache", d.mismatch_cost, 0.0
        s_val = obs_cost if switch_cost is None else float(switch_cost)
        s_cost = self.observe(q_idx, obs_cost, arm_costs=None)
        return "llm", 0.0, (s_val if s_cost > 0 else 0.0)
