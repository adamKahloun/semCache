from __future__ import annotations

import math

import numpy as np

from semcache.types import CacheDecision
from .base import CachePolicy
from .registry import register_policy
from .reverse_greedy import reverse_greedy


@register_policy("clcb")
class CLCB_SC_LS(CachePolicy):
    """
    Algorithm 3: CLCB-SC-LS (Combinatorial LCB with Low Switching).
    Online semantic caching over finite (or dynamically populated) query arms.
    """

    def __init__(
        self,
        m: int,
        dist_matrix: np.ndarray,
        k: int,
        T: int = 10_000,
        c_min: float = 0.0,
        c_max: float = 1.0,
        bonus_scale: float = 1.0,
        decay: float = 1.0,
    ):
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0.0, 1.0].")
        super().__init__(dist_matrix=dist_matrix, k=k)
        self.m = m
        self.T = max(2, T)
        self.c_min = c_min
        self.c_max = c_max
        self.bonus_scale = bonus_scale
        self.decay = decay

        self.t = 0
        self.t_eff = 0.0
        self.n_p = np.zeros(m, dtype=np.float64)
        self.n_c = np.zeros(m, dtype=np.float64)
        self.l_c = np.zeros(m, dtype=np.float64)

        # Stage-based low-switching trigger (doubles whenever any arm doubles n_c)
        self.last_n_c = np.zeros(m, dtype=np.float64)
        self.cache: list[int] = []

        self._bonus_num = math.log(4.0 * m * (self.T ** 3))

    def active_arms(self) -> set[int]:
        return set(self.cache)

    def _estimates(self) -> tuple[np.ndarray, np.ndarray]:
        p_hat = self.n_p / max(1.0, self.t_eff)
        c_lcb = np.full(self.m, self.c_min, dtype=np.float64)
        seen = self.n_c > 0
        if np.any(seen):
            c_hat = self.l_c[seen] / self.n_c[seen]
            bonus = self.bonus_scale * np.sqrt(self._bonus_num / (2.0 * self.n_c[seen]))
            c_lcb[seen] = np.maximum(self.c_min, c_hat - bonus)
        return p_hat, c_lcb

    def _should_switch(self) -> bool:
        """Doubling condition for low-switching stage transitions."""
        if self.t == 1:
            return True
        return bool(np.any(self.n_c >= 2.0 * np.maximum(1.0, self.last_n_c)))

    def _select_cache(
        self,
        p_hat: np.ndarray,
        c_lcb: np.ndarray,
        available_arms: set[int] | None = None,
    ) -> list[int]:
        """
        Select up to `k` arms from actually observed/populated arms (`n_c > 0`),
        optionally restricted to `available_arms` (arms whose cached responses
        are still in memory).
        """
        if available_arms is not None:
            observed = np.array(
                sorted(a for a in available_arms if 0 <= a < self.m and self.n_c[a] > 0),
                dtype=np.intp,
            )
        else:
            observed = np.flatnonzero(self.n_c > 0)
        if observed.size == 0:
            return []
        if observed.size <= self.k:
            return observed.tolist()
        sub_p = p_hat[observed]
        sub_c = c_lcb[observed]
        sub_dist = self.dist_matrix[np.ix_(observed, observed)]
        sub_sel = reverse_greedy(sub_p, sub_c, sub_dist, self.k)
        return [int(observed[i]) for i in sub_sel]

    def decide(self, arm: int) -> CacheDecision:
        """Pure decision step (does not mutate cache contents)."""
        self.t += 1
        if self.decay < 1.0:
            self.n_p *= self.decay
            self.n_c *= self.decay
            self.l_c *= self.decay
            self.last_n_c *= self.decay
            self.t_eff = self.t_eff * self.decay + 1.0
        else:
            self.t_eff += 1.0
        self.n_p[arm] += 1.0

        if not self.cache:
            return CacheDecision(action="llm", mismatch_cost=0.0, matched_arm=None)

        _, c_lcb = self._estimates()
        dists = self.dist_matrix[arm, self.cache]
        best_pos = int(np.argmin(dists))
        min_d = float(dists[best_pos])
        matched_q = self.cache[best_pos]

        # Call LLM if optimistic serving cost is lower than mismatch distance
        if c_lcb[arm] < min_d:
            return CacheDecision(action="llm", mismatch_cost=0.0, matched_arm=None)
        return CacheDecision(action="cache", mismatch_cost=min_d, matched_arm=matched_q)

    def observe(
        self,
        arm: int,
        observed_cost: float | None,
        arm_costs: np.ndarray | None = None,
        available_arms: set[int] | None = None,
    ) -> float:
        """Record feedback after serving `arm` and rebuild cache on stage trigger."""
        if observed_cost is not None:
            self.n_c[arm] += 1.0
            self.l_c[arm] += observed_cost

        # Keep filling empty slots immediately during cold-start warm-up
        if observed_cost is not None and len(self.cache) < self.k and arm not in self.cache:
            self.cache.append(arm)
            self.num_switches += 1
            return float(arm_costs[arm]) if arm_costs is not None else float(observed_cost)

        if not self._should_switch():
            return 0.0

        p_hat, c_lcb = self._estimates()
        new_cache = self._select_cache(p_hat, c_lcb, available_arms=available_arms)
        added = set(new_cache) - set(self.cache)
        if arm_costs is not None:
            switch_cost = float(sum(arm_costs[q] for q in added))
        else:
            switch_cost = 0.0

        if new_cache != self.cache:
            self.num_switches += 1
        self.cache = new_cache
        self.last_n_c = self.n_c.copy()
        return switch_cost

    # Backwards-compatible aliases used by existing benchmark scripts
    def serve(self, q_idx: int) -> tuple[str, float, int | None]:
        d = self.decide(q_idx)
        return d.action, d.mismatch_cost, d.matched_arm

    def update(
        self,
        q_idx: int,
        observed_cost: float | None,
        true_costs: np.ndarray,
    ) -> float:
        return self.observe(q_idx, observed_cost, true_costs)
