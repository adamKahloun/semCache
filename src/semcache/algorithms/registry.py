from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .base import CachePolicy

PolicyFactory = Callable[..., CachePolicy]
POLICY_REGISTRY: dict[str, PolicyFactory] = {}


def register_policy(name: str) -> Callable[[type[CachePolicy]], type[CachePolicy]]:
    """Decorator to register a CachePolicy subclass under a CLI/API name."""

    def decorator(cls: type[CachePolicy]) -> type[CachePolicy]:
        key = name.lower()
        cls.name = key
        POLICY_REGISTRY[key] = cls
        return cls

    return decorator


def list_policies() -> list[str]:
    """Return sorted names of all registered caching policies."""
    return sorted(POLICY_REGISTRY.keys())


def create_policy(
    name: str,
    *,
    dist_matrix: np.ndarray,
    k: int,
    m: int | None = None,
    T: int = 10_000,
    threshold: float = 0.25,
    bonus_scale: float = 0.1,
    decay: float = 1.0,
    **extra: Any,
) -> CachePolicy:
    """
    Instantiate any registered caching policy using a uniform keyword signature.
    """
    key = name.lower()
    if key not in POLICY_REGISTRY:
        available = ", ".join(list_policies())
        raise ValueError(f"Unknown policy {name!r}. Available: {available}")

    cls = POLICY_REGISTRY[key]
    if key == "clcb":
        n_arms = m if m is not None else dist_matrix.shape[0]
        return cls(
            m=n_arms,
            dist_matrix=dist_matrix,
            k=k,
            T=T,
            bonus_scale=bonus_scale,
            decay=decay,
            **extra,
        )
    return cls(dist_matrix=dist_matrix, k=k, threshold=threshold, **extra)
