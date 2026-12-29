from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from semcache.algorithms import CachePolicy, create_policy
from semcache.embedding import OnlineSemanticClusterer
from .config import ProxyConfig


@dataclass
class CachedEntry:
    prompt: str
    response_payload: dict
    response_text: str
    response_emb: np.ndarray | None
    cost_usd: float
    created_at: float
    prompt_tokens: int
    completion_tokens: int
    size_bytes: int = 0


def _estimate_entry_bytes(
    prompt: str,
    response_text: str,
    response_emb: np.ndarray | None,
) -> int:
    n = len(prompt.encode("utf-8")) + len(response_text.encode("utf-8"))
    if response_emb is not None:
        n += int(response_emb.nbytes)
    return max(1, n)


@dataclass
class ArenaDecision:
    policy_name: str
    action: str  # "cache" or "llm"
    arm: int
    matched_arm: int | None
    distance: float
    lookup_ms: float
    exact_hit: bool = False
    cached_entry: CachedEntry | None = None


class PolicySlot:
    """Wraps a single caching policy with bounded response storage and live telemetry."""

    def __init__(self, name: str, config: ProxyConfig, initial_dist: np.ndarray):
        self.name = name
        self.config = config
        self.response_cache: dict[int, CachedEntry] = {}

        self.policy: CachePolicy = create_policy(
            name,
            m=config.max_clusters,
            dist_matrix=initial_dist,
            k=config.k,
            T=10_000,
            threshold=config.baseline_threshold,
            bonus_scale=config.bonus_scale,
            decay=config.decay,
        )

        self.requests = 0
        self.hits = 0
        self.misses = 0
        self.exact_hits = 0
        self.evictions = 0
        self.ttl_expirations = 0
        self.memory_bytes = 0
        self.memory_evictions = 0
        self.llm_cost_usd = 0.0
        self.saved_cost_usd = 0.0
        self.total_tokens_used = 0
        self.total_tokens_saved = 0
        self.lookup_ms: deque[float] = deque(maxlen=5000)
        self.shadow_ans_sims: deque[float] = deque(maxlen=1000)

    def _is_expired(self, entry: CachedEntry, now: float) -> bool:
        if self.config.ttl_seconds is None:
            return False
        return (now - entry.created_at) > self.config.ttl_seconds

    def update_dist_matrix(self, dist: np.ndarray) -> None:
        self.policy.update_dist_matrix(dist)

    def decide(self, arm: int, dist: np.ndarray, now: float) -> ArenaDecision:
        t0 = time.perf_counter()
        decision = self.policy.decide(arm)
        action = decision.action
        d = decision.mismatch_cost
        matched_arm = decision.matched_arm

        if action == "cache":
            if matched_arm is None or matched_arm not in self.response_cache:
                action = "llm"
                matched_arm = None
            elif self._is_expired(self.response_cache[matched_arm], now):
                removed = self.response_cache.pop(matched_arm)
                self.memory_bytes = max(0, self.memory_bytes - removed.size_bytes)
                self.ttl_expirations += 1
                action = "llm"
                matched_arm = None
            elif (
                self.name == "clcb"
                and self.config.max_dist is not None
                and float(dist[arm, matched_arm]) > self.config.max_dist
            ):
                action = "llm"
                matched_arm = None

        lookup_ms = (time.perf_counter() - t0) * 1000.0
        entry = (
            self.response_cache.get(matched_arm)
            if (action == "cache" and matched_arm is not None)
            else None
        )
        return ArenaDecision(
            policy_name=self.name,
            action=action,
            arm=arm,
            matched_arm=matched_arm,
            distance=float(d),
            lookup_ms=lookup_ms,
            cached_entry=entry,
        )

    def observe(
        self,
        decision: ArenaDecision,
        arm_costs: np.ndarray,
        served_from_cache: bool,
        real_cost_usd: float,
        norm_cost: float,
        prompt_tokens: int,
        completion_tokens: int,
        new_entry: CachedEntry | None,
        fresh_resp_emb: np.ndarray | None = None,
    ) -> None:
        self.requests += 1
        self.lookup_ms.append(decision.lookup_ms)
        total_tok = prompt_tokens + completion_tokens

        if decision.action == "cache" and decision.cached_entry is not None:
            self.hits += 1
            if decision.exact_hit:
                self.exact_hits += 1
            self.saved_cost_usd += decision.cached_entry.cost_usd
            self.total_tokens_saved += (
                decision.cached_entry.prompt_tokens + decision.cached_entry.completion_tokens
            )
            # In shadow mode we also have the fresh response -> measure answer similarity
            if (
                not served_from_cache
                and fresh_resp_emb is not None
                and decision.cached_entry.response_emb is not None
            ):
                sim = float(decision.cached_entry.response_emb @ fresh_resp_emb)
                self.shadow_ans_sims.append(sim)

            if not decision.exact_hit:
                self.policy.observe(
                    decision.arm,
                    None,
                    arm_costs,
                    available_arms=set(self.response_cache.keys()),
                )
                self._sync_cache(None)
        else:
            self.misses += 1
            self.llm_cost_usd += real_cost_usd
            self.total_tokens_used += total_tok
            avail = set(self.response_cache.keys())
            if new_entry is not None:
                avail.add(decision.arm)
            self.policy.observe(decision.arm, norm_cost, arm_costs, available_arms=avail)
            self._sync_cache((decision.arm, new_entry) if new_entry is not None else None)

    def _sync_cache(self, inserted: tuple[int, CachedEntry] | None) -> None:
        active_set = self.policy.active_arms()
        for key in list(self.response_cache.keys()):
            if key not in active_set:
                removed = self.response_cache.pop(key)
                self.memory_bytes = max(0, self.memory_bytes - removed.size_bytes)
                self.evictions += 1
        if inserted is not None and inserted[0] in active_set:
            key, entry = inserted
            if key in self.response_cache:
                self.memory_bytes = max(0, self.memory_bytes - self.response_cache[key].size_bytes)
            self.response_cache[key] = entry
            self.memory_bytes += entry.size_bytes

        # Optional RAM byte budget (evict oldest entries first when over max_memory_mb)
        if self.config.max_memory_mb is not None:
            limit_bytes = int(self.config.max_memory_mb * 1024 * 1024)
            while self.memory_bytes > limit_bytes and self.response_cache:
                victim = min(self.response_cache, key=lambda k: self.response_cache[k].created_at)
                removed = self.response_cache.pop(victim)
                self.memory_bytes = max(0, self.memory_bytes - removed.size_bytes)
                self.evictions += 1
                self.memory_evictions += 1

    def stats(self) -> dict:
        n = max(1, self.requests)
        lat = list(self.lookup_ms)
        sims = list(self.shadow_ans_sims)
        return {
            "policy": self.name,
            "requests": self.requests,
            "hits": self.hits,
            "misses": self.misses,
            "exact_hits": self.exact_hits,
            "hit_rate_pct": round(self.hits / n * 100.0, 2),
            "cache_size": len(self.response_cache),
            "capacity": self.config.k,
            "memory_mb": round(self.memory_bytes / (1024 * 1024), 4),
            "max_memory_mb": self.config.max_memory_mb,
            "evictions": self.evictions,
            "memory_evictions": self.memory_evictions,
            "ttl_expirations": self.ttl_expirations,
            "switches": self.policy.num_switches,
            "llm_cost_usd": round(self.llm_cost_usd, 6),
            "est_saved_usd": round(self.saved_cost_usd, 6),
            "est_saved_per_1k_usd": round((self.saved_cost_usd / n) * 1000.0, 4),
            "tokens_used": self.total_tokens_used,
            "tokens_saved": self.total_tokens_saved,
            "shadow_avg_ans_sim": round(float(np.mean(sims)), 4) if sims else None,
            "lookup_p50_ms": round(float(np.percentile(lat, 50)), 3) if lat else 0.0,
            "lookup_p95_ms": round(float(np.percentile(lat, 95)), 3) if lat else 0.0,
        }


class ShadowArena:
    """
    Runs one or more semantic caching policies side-by-side over live traffic.

    - In `mode="shadow"`, every request is forwarded to the LLM while every
      configured policy logs what it *would* have done, real USD savings, cache
      churn, lookup latency, and cross-prompt answer similarity.
    - In `mode="active"`, `active_policy` serves cache hits directly while the
      other configured policies keep tracking metrics in the background.
    """

    def __init__(self, config: ProxyConfig, encoder, tenant_id: str = "default"):
        self.config = config
        self.encoder = encoder
        self.tenant_id = tenant_id
        self.dim = int(encoder.encode(["semcache dimension probe"]).shape[1])

        self.clusterer = OnlineSemanticClusterer(
            max_clusters=config.max_clusters,
            dim=self.dim,
            merge_threshold=config.merge_threshold,
        )
        self._last_num_active = 0
        self._last_cluster_evictions = 0
        self._dist = self.clusterer.dist_matrix()
        self.arm_costs = np.full(config.max_clusters, 0.5, dtype=np.float64)
        self._recent_usd: deque[float] = deque(maxlen=500)
        self._running_scale_usd = 0.0
        self._obs_arm_usd: dict[int, float] = {}
        self._lock = threading.RLock()

        self.slots: dict[str, PolicySlot] = {
            name: PolicySlot(name, config, self._dist) for name in config.policies
        }
        self._exact_cache: dict[str, CachedEntry] = {}
        self._exact_memory_bytes = 0
        self.recent_events: deque[dict] = deque(maxlen=50)

    def _hash_prompt(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.tenant_id}:{prompt.strip()}".encode("utf-8")).hexdigest()

    def _trim_exact_cache(self) -> None:
        if self.config.max_memory_mb is None:
            return
        limit_bytes = int(self.config.max_memory_mb * 1024 * 1024)
        while self._exact_memory_bytes > limit_bytes and self._exact_cache:
            victim = min(self._exact_cache, key=lambda k: self._exact_cache[k].created_at)
            removed = self._exact_cache.pop(victim)
            self._exact_memory_bytes = max(0, self._exact_memory_bytes - removed.size_bytes)

    def _assign_arm(self, prompt: str) -> tuple[int, float]:
        emb = self.encoder.encode([prompt])[0]
        arm, d = self.clusterer.assign(emb, update=True)
        if (
            self.clusterer.num_active != self._last_num_active
            or self.clusterer.cluster_evictions != self._last_cluster_evictions
        ):
            self._last_num_active = self.clusterer.num_active
            self._last_cluster_evictions = self.clusterer.cluster_evictions
            self._dist = self.clusterer.dist_matrix()
            for slot in self.slots.values():
                slot.update_dist_matrix(self._dist)
        return arm, d

    def prepare(self, prompt: str) -> tuple[dict[str, ArenaDecision], ArenaDecision]:
        """
        Evaluate all configured policies for an incoming prompt (thread-safe).
        Returns (all_decisions, primary_decision).
        """
        with self._lock:
            now = time.time()
            prompt_hash = self._hash_prompt(prompt)

            # Tier 1: exact-match hash lookup (<1 ms)
            if self.config.enable_exact_cache and prompt_hash in self._exact_cache:
                entry = self._exact_cache[prompt_hash]
                if self.config.ttl_seconds is None or (now - entry.created_at) <= self.config.ttl_seconds:
                    arm, _ = self._assign_arm(prompt)
                    decisions = {
                        name: ArenaDecision(
                            policy_name=name,
                            action="cache",
                            arm=arm,
                            matched_arm=arm,
                            distance=0.0,
                            lookup_ms=0.1,
                            exact_hit=True,
                            cached_entry=entry,
                        )
                        for name in self.slots
                    }
                    return decisions, decisions[self.config.active_policy]
                removed = self._exact_cache.pop(prompt_hash)
                self._exact_memory_bytes = max(0, self._exact_memory_bytes - removed.size_bytes)

            # Tier 2: semantic clustering + per-policy decision
            arm, _ = self._assign_arm(prompt)
            decisions = {
                name: slot.decide(arm, self._dist, now) for name, slot in self.slots.items()
            }
            return decisions, decisions[self.config.active_policy]

    def record(
        self,
        prompt: str,
        decisions: dict[str, ArenaDecision],
        served_from_cache: bool,
        response_payload: dict | None = None,
        response_text: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        """Update every policy slot after a request finishes (thread-safe)."""
        with self._lock:
            now = time.time()
            cost_usd = (
                (prompt_tokens / 1_000_000.0) * self.config.input_per_1m_usd
                + (completion_tokens / 1_000_000.0) * self.config.output_per_1m_usd
            )
            new_entry: CachedEntry | None = None
            fresh_resp_emb: np.ndarray | None = None

            if not served_from_cache and response_payload is not None:
                if response_text:
                    fresh_resp_emb = self.encoder.encode([response_text])[0]
                new_entry = CachedEntry(
                    prompt=prompt,
                    response_payload=response_payload,
                    response_text=response_text,
                    response_emb=fresh_resp_emb,
                    cost_usd=cost_usd,
                    created_at=now,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    size_bytes=_estimate_entry_bytes(prompt, response_text, fresh_resp_emb),
                )
                if self.config.cost_scale_usd is None:
                    prev_scale = self._running_scale_usd
                    self._recent_usd.append(cost_usd)
                    # Use running p95 so a single outlier prompt doesn't shrink normal costs
                    self._running_scale_usd = float(np.percentile(self._recent_usd, 95))
                    scale = max(self._running_scale_usd, 1e-12)
                    primary_arm = decisions[self.config.active_policy].arm
                    self._obs_arm_usd[primary_arm] = cost_usd
                    if prev_scale > 0.0 and abs(self._running_scale_usd - prev_scale) / prev_scale > 0.05:
                        for a, usd in self._obs_arm_usd.items():
                            self.arm_costs[a] = min(1.0, usd / scale)
                    else:
                        self.arm_costs[primary_arm] = min(1.0, cost_usd / scale)
                else:
                    scale = max(self.config.cost_scale_usd, 1e-12)
                    primary_arm = decisions[self.config.active_policy].arm
                    self.arm_costs[primary_arm] = min(1.0, cost_usd / scale)
                if self.config.enable_exact_cache:
                    p_hash = self._hash_prompt(prompt)
                    if p_hash in self._exact_cache:
                        self._exact_memory_bytes = max(
                            0, self._exact_memory_bytes - self._exact_cache[p_hash].size_bytes
                        )
                    self._exact_cache[p_hash] = new_entry
                    self._exact_memory_bytes += new_entry.size_bytes
                    self._trim_exact_cache()
            else:
                scale = max(
                    self.config.cost_scale_usd if self.config.cost_scale_usd is not None else self._running_scale_usd,
                    1e-12,
                )

            norm_cost = min(1.0, cost_usd / scale) if scale > 1e-12 else 0.5

            for name, slot in self.slots.items():
                slot.observe(
                    decision=decisions[name],
                    arm_costs=self.arm_costs,
                    served_from_cache=served_from_cache,
                    real_cost_usd=cost_usd,
                    norm_cost=norm_cost,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    new_entry=new_entry,
                    fresh_resp_emb=fresh_resp_emb,
                )

            primary = decisions[self.config.active_policy]
            if served_from_cache:
                status = "EXACT_HIT" if primary.exact_hit else "HIT"
            elif self.config.mode == "shadow" and primary.action == "cache":
                status = "SHADOW_EXACT_HIT" if primary.exact_hit else "SHADOW_HIT"
            elif self.config.mode == "shadow":
                status = "SHADOW_MISS"
            else:
                status = "MISS"

            self.recent_events.append(
                {
                    "ts": now,
                    "prompt": prompt[:240],
                    "arm": primary.arm,
                    "status": status,
                    "served_from_cache": served_from_cache,
                    "distance": round(primary.distance, 4),
                    "lookup_ms": round(primary.lookup_ms, 2),
                    "cost_usd": round(cost_usd, 6),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "per_policy": {name: decisions[name].action for name in self.slots},
                }
            )

    def live_snapshot(self) -> dict:
        """Return arena report plus newest-first recent prompt events for the dashboard."""
        with self._lock:
            snap = self.report()
            snap["recent_events"] = list(reversed(self.recent_events))
            return snap

    def report(self) -> dict:
        """Return full arena leaderboard plus a data-driven policy recommendation."""
        with self._lock:
            leaderboard = [slot.stats() for slot in self.slots.values()]
            leaderboard.sort(
                key=lambda r: (r["est_saved_per_1k_usd"], -r["switches"]),
                reverse=True,
            )
            recommended = leaderboard[0]["policy"] if leaderboard else self.config.active_policy
            reason = "highest estimated USD saved per 1k queries with lowest switch count tie-break"
            return {
                "tenant_id": self.tenant_id,
                "mode": self.config.mode,
                "active_policy": self.config.active_policy,
                "clusters_active": self.clusterer.num_active,
                "max_clusters": self.config.max_clusters,
                "cluster_evictions": self.clusterer.cluster_evictions,
                "pricing": {
                    "input_per_1m_usd": self.config.input_per_1m_usd,
                    "output_per_1m_usd": self.config.output_per_1m_usd,
                },
                "recommended_policy": recommended,
                "recommendation_reason": reason,
                "leaderboard": leaderboard,
            }
