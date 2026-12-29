from __future__ import annotations

from dataclasses import dataclass, field


SUPPORTED_POLICIES = ("clcb", "gdsf", "slru", "lfu", "lru", "naive", "exact")


@dataclass
class ProxyConfig:
    """Configuration for the OpenAI-compatible semantic caching proxy and shadow arena."""

    mode: str = "shadow"  # "shadow" (always forward to LLM) or "active" (serve cache hits)
    active_policy: str = "clcb"
    policies: list[str] = field(default_factory=lambda: ["clcb", "gdsf", "slru", "lfu", "lru", "naive", "exact"])

    # Memory & clustering bounds
    k: int = 1000
    max_memory_mb: float | None = None  # Optional RAM byte cap (prompt + response + embedding)
    max_clusters: int = 1024
    merge_threshold: float = 0.20
    ttl_seconds: float | None = None  # None disables TTL expiration

    # Policy hyperparameters
    baseline_threshold: float = 0.25
    bonus_scale: float = 0.1
    decay: float = 0.995
    max_dist: float | None = 0.30  # Hard semantic safety cap for CLCB hits

    # Tiered filtering: fast exact-match hash lookup before semantic clustering
    enable_exact_cache: bool = True

    # Pricing used to convert real token usage into USD cost
    input_per_1m_usd: float = 2.50
    output_per_1m_usd: float = 10.00
    cost_scale_usd: float | None = None  # None = auto-calibrate from live observed LLM costs

    # Upstream OpenAI-compatible LLM endpoint
    upstream_url: str = "https://api.openai.com/v1"
    upstream_api_key: str = ""
    request_timeout_s: float = 180.0

    # Encoder backend ("hash" for zero-dep local testing, "transformers" for MiniLM)
    encoder_name: str = "transformers"
    encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    tenant_header: str = "X-Tenant-Id"
    enable_dashboard: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("shadow", "active"):
            raise ValueError(f"mode must be 'shadow' or 'active', got {self.mode!r}")
        for p in self.policies:
            if p not in SUPPORTED_POLICIES:
                raise ValueError(f"Unsupported policy {p!r}. Choose from {SUPPORTED_POLICIES}.")
        if self.active_policy not in self.policies:
            self.policies.insert(0, self.active_policy)
