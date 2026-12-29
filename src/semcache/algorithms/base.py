from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from semcache.types import CacheDecision


class CachePolicy(ABC):
    """
    Abstract base class for semantic caching policies.

    Subclasses implement:
      - `decide(arm)`: decide whether to serve from cache or call the LLM.
      - `observe(arm, observed_cost, arm_costs)`: update internal state after
        serving the request and return any switching cost incurred.
      - `active_arms()`: return the set of arm IDs currently retained in cache.
    """

    name: str = "base"

    def __init__(self, dist_matrix: np.ndarray, k: int):
        self.dist_matrix = dist_matrix
        self.k = k
        self.num_switches = 0

    def update_dist_matrix(self, dist_matrix: np.ndarray) -> None:
        """Replace the pairwise distance matrix (e.g., when new clusters form)."""
        self.dist_matrix = dist_matrix

    @abstractmethod
    def active_arms(self) -> set[int]:
        """Return the set of arm IDs currently stored in the cache."""

    @abstractmethod
    def decide(self, arm: int) -> CacheDecision:
        """Decide "cache" or "llm" for an incoming cluster arm."""

    @abstractmethod
    def observe(
        self,
        arm: int,
        observed_cost: float | None,
        arm_costs: np.ndarray | None = None,
        available_arms: set[int] | None = None,
    ) -> float:
        """
        Update policy state after serving `arm`.
        `observed_cost` is None on a cache hit, or the realized serving cost on a miss.
        Returns switching cost incurred on this step.
        """
