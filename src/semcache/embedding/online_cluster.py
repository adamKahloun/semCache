from __future__ import annotations

import numpy as np


class OnlineSemanticClusterer:
    """
    Maps a stream of continuous L2-normalized embeddings into at most
    `max_clusters` discrete semantic arms suitable for finite-set bandits
    (CLCB-SC-LS, CUCB-SC, Reverse_Greedy).
    """

    def __init__(
        self,
        max_clusters: int,
        dim: int,
        merge_threshold: float = 0.25,
        evict_cold: bool = True,
    ):
        if max_clusters <= 0:
            raise ValueError("max_clusters must be positive.")
        if dim <= 0:
            raise ValueError("dim must be positive.")

        self.max_clusters = max_clusters
        self.dim = dim
        self.merge_threshold = merge_threshold
        self.evict_cold = evict_cold

        self.centroids = np.zeros((max_clusters, dim), dtype=np.float64)
        self.counts = np.zeros(max_clusters, dtype=np.int64)
        self.last_used = np.zeros(max_clusters, dtype=np.int64)
        self._tick = 0
        self.num_active = 0
        self.cluster_evictions = 0

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            return vec / norm
        return vec

    def assign(self, embedding: np.ndarray, update: bool = True) -> tuple[int, float]:
        """
        Assign a single embedding to an arm id in [0, max_clusters - 1].
        Returns (arm_id, cosine_distance_to_assigned_centroid).
        """
        e = self._normalize(np.asarray(embedding, dtype=np.float64))
        if update:
            self._tick += 1

        if self.num_active == 0:
            if update:
                self.centroids[0] = e
                self.counts[0] = 1
                self.last_used[0] = self._tick
                self.num_active = 1
            return 0, 0.0

        active = self.centroids[: self.num_active]
        dists = np.clip(1.0 - active @ e, 0.0, 2.0)
        best_arm = int(np.argmin(dists))
        min_dist = float(dists[best_arm])

        if min_dist > self.merge_threshold:
            if self.num_active < self.max_clusters:
                new_arm = self.num_active
                if update:
                    self.centroids[new_arm] = e
                    self.counts[new_arm] = 1
                    self.last_used[new_arm] = self._tick
                    self.num_active += 1
                return new_arm, 0.0
            if self.evict_cold:
                victim = int(np.argmin(self.last_used[: self.num_active]))
                if update:
                    self.centroids[victim] = e
                    self.counts[victim] = 1
                    self.last_used[victim] = self._tick
                    self.cluster_evictions += 1
                return victim, 0.0

        if update:
            n = self.counts[best_arm]
            updated = (self.centroids[best_arm] * n + e) / (n + 1)
            self.centroids[best_arm] = self._normalize(updated)
            self.counts[best_arm] = n + 1
            self.last_used[best_arm] = self._tick

        return best_arm, min_dist

    def assign_batch(self, embeddings: np.ndarray, update: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Assign a batch of embeddings of shape (n, dim)."""
        n = embeddings.shape[0]
        arms = np.empty(n, dtype=np.int64)
        dists = np.empty(n, dtype=np.float64)
        for i in range(n):
            arms[i], dists[i] = self.assign(embeddings[i], update=update)
        return arms, dists

    def dist_matrix(self) -> np.ndarray:
        """
        Return a fixed (max_clusters, max_clusters) cosine distance matrix.
        Unused cluster slots have distance 2.0 to all other slots (0.0 on diagonal).
        """
        d = np.full((self.max_clusters, self.max_clusters), 2.0, dtype=np.float64)
        np.fill_diagonal(d, 0.0)
        if self.num_active > 0:
            active = self.centroids[: self.num_active]
            sub = np.clip(1.0 - active @ active.T, 0.0, 2.0)
            np.fill_diagonal(sub, 0.0)
            d[: self.num_active, : self.num_active] = sub
        return d

    def active_dist_matrix(self) -> np.ndarray:
        """Return cosine distance matrix over only active clusters."""
        if self.num_active == 0:
            return np.empty((0, 0), dtype=np.float64)
        active = self.centroids[: self.num_active]
        sub = np.clip(1.0 - active @ active.T, 0.0, 2.0)
        np.fill_diagonal(sub, 0.0)
        return sub
