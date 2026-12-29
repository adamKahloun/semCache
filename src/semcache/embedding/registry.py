from __future__ import annotations

from typing import Any, Callable

from .encoder import CallableEncoder, TextEncoder

ENCODER_REGISTRY: dict[str, type] = {}


def register_encoder(name: str) -> Callable[[type], type]:
    """Decorator to register a TextEncoder class under a CLI/API name."""

    def decorator(cls: type) -> type:
        ENCODER_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def list_encoders() -> list[str]:
    """Return sorted names of all registered embedding encoders."""
    return sorted(ENCODER_REGISTRY.keys())


def create_encoder(
    encoder: str | Callable[[list[str]], Any],
    **kwargs: Any,
) -> TextEncoder:
    """
    Create a TextEncoder by registered name or wrap a custom callable
    (GPTCache-style `embedding_func`).
    """
    if callable(encoder):
        return CallableEncoder(encoder)

    key = encoder.lower()
    if key not in ENCODER_REGISTRY:
        available = ", ".join(list_encoders())
        raise ValueError(f"Unknown encoder {encoder!r}. Available: {available}")
    return ENCODER_REGISTRY[key](**kwargs)
