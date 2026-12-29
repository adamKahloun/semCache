from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CacheDecision:
    """Uniform decision returned by every CachePolicy.decide() call."""

    action: str  # "cache" or "llm"
    mismatch_cost: float
    matched_arm: int | None = None
