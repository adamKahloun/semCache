"""
Non-intrusive, fail-open wrapper for the OpenAI Python client (GPTCache-style).

Usage:
    from openai import OpenAI
    import semcache

    client = semcache.wrap(OpenAI(), mode="shadow", active_policy="clcb")
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Where is my new card?"}],
    )

If anything inside `semcache` fails, the wrapper silently falls back to the
real upstream OpenAI call so your application never breaks.
"""

from __future__ import annotations

from typing import Any, Callable

from semcache.embedding import create_encoder
from semcache.proxy.arena import ShadowArena
from semcache.proxy.config import ProxyConfig


def _extract_prompt(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
    return "\n".join(parts).strip()


def _response_to_dict(resp: Any) -> dict[str, Any]:
    if isinstance(resp, dict):
        return resp
    if hasattr(resp, "model_dump"):
        return resp.model_dump()
    return {}


def _extract_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


class _CachedCompletions:
    def __init__(self, orig_create: Callable[..., Any], arena: ShadowArena, mode: str):
        self._orig_create = orig_create
        self.arena = arena
        self.mode = mode
        self._response_cls: type | None = None

    def _restore_response(self, payload: dict[str, Any]) -> Any:
        """Return the same Pydantic model type (e.g. ChatCompletion) that the SDK returns."""
        if self._response_cls is not None and hasattr(self._response_cls, "model_validate"):
            try:
                return self._response_cls.model_validate(payload)
            except Exception:
                pass
        return payload

    def create(self, *args: Any, **kwargs: Any) -> Any:
        # Bypass caching for streaming calls or tool/function calls
        if kwargs.get("stream") or kwargs.get("tools"):
            return self._orig_create(*args, **kwargs)

        messages = kwargs.get("messages") or []
        prompt = _extract_prompt(messages)
        if not prompt:
            return self._orig_create(*args, **kwargs)

        decisions = None
        primary = None
        try:
            decisions, primary = self.arena.prepare(prompt)
            if (
                self.mode == "active"
                and primary.action == "cache"
                and primary.cached_entry is not None
            ):
                self.arena.record(
                    prompt=prompt,
                    decisions=decisions,
                    served_from_cache=True,
                    prompt_tokens=primary.cached_entry.prompt_tokens,
                    completion_tokens=primary.cached_entry.completion_tokens,
                )
                return self._restore_response(primary.cached_entry.response_payload)
        except Exception:
            # Fail-open: never break the caller's LLM request
            return self._orig_create(*args, **kwargs)

        # Shadow mode OR active-mode cache miss -> call the real client
        resp = self._orig_create(*args, **kwargs)

        try:
            if not isinstance(resp, dict) and hasattr(resp, "model_validate"):
                self._response_cls = type(resp)
            payload = _response_to_dict(resp)
            usage = payload.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            text = _extract_text(payload)
            self.arena.record(
                prompt=prompt,
                decisions=decisions,
                served_from_cache=False,
                response_payload=payload,
                response_text=text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )
        except Exception:
            pass

        return resp


def wrap(
    client: Any,
    *,
    mode: str = "shadow",
    active_policy: str = "clcb",
    policies: list[str] | None = None,
    encoder: str | Callable[[list[str]], Any] = "transformers",
    encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    k: int = 1000,
    max_memory_mb: float | None = None,
    max_clusters: int = 1024,
    max_dist: float | None = 0.30,
    decay: float = 0.995,
    input_per_1m_usd: float = 2.50,
    output_per_1m_usd: float = 10.00,
) -> Any:
    """
    Wrap an OpenAI-compatible Python client in-place with fail-open semantic caching.
    Attaches `client.semcache_arena` so you can inspect `client.semcache_arena.report()` anytime.
    """
    cfg = ProxyConfig(
        mode=mode,
        active_policy=active_policy,
        policies=policies or ["clcb", "gdsf", "slru", "lfu", "lru", "naive", "exact"],
        k=k,
        max_memory_mb=max_memory_mb,
        max_clusters=max_clusters,
        max_dist=max_dist,
        decay=decay,
        input_per_1m_usd=input_per_1m_usd,
        output_per_1m_usd=output_per_1m_usd,
    )
    enc = (
        create_encoder("hash", dim=256)
        if encoder == "hash"
        else (create_encoder(encoder) if callable(encoder) else create_encoder(encoder, model_name=encoder_model))
    )
    arena = ShadowArena(cfg, enc)
    orig_create = client.chat.completions.create
    client.chat.completions.create = _CachedCompletions(orig_create, arena, mode).create
    client.semcache_arena = arena
    return client
