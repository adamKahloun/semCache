"""
OpenAI-compatible FastAPI proxy with multi-policy Shadow Arena.

Usage:
  pip install -e ".[proxy,embeddings]"
  semcache-proxy --mode shadow --policies clcb,lfu,lru,naive --upstream https://api.openai.com/v1
"""

import argparse
import os
from typing import Any

import httpx

from semcache.embedding import create_encoder, list_encoders
from .arena import ShadowArena
from .config import ProxyConfig


def _extract_prompt(messages: list[dict[str, Any]]) -> str:
    """Extract concatenated user text from an OpenAI chat messages payload."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
    return "\n".join(parts).strip()


def _extract_response_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _build_encoder(config: ProxyConfig):
    if config.encoder_name == "hash":
        return create_encoder("hash", dim=256)
    return create_encoder(config.encoder_name, model_name=config.encoder_model)


def create_app(config: ProxyConfig):
    """Build and return the FastAPI application."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse

    encoder = _build_encoder(config)
    arenas: dict[str, ShadowArena] = {}
    app = FastAPI(
        title="semcache",
        version="0.1.0",
        description="OpenAI-compatible semantic caching proxy with multi-policy Shadow Arena",
    )

    def get_arena(tenant_id: str) -> ShadowArena:
        if tenant_id not in arenas:
            arenas[tenant_id] = ShadowArena(config, encoder, tenant_id=tenant_id)
        return arenas[tenant_id]

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": config.mode, "active_policy": config.active_policy}

    @app.get("/metrics")
    def metrics(request: Request):
        tenant_id = request.headers.get(config.tenant_header, "default")
        arena = get_arena(tenant_id)
        slot = arena.slots[config.active_policy]
        return {
            "mode": config.mode,
            "tenant_id": tenant_id,
            "active_policy": slot.stats(),
        }

    @app.get("/arena")
    def arena_report(request: Request):
        tenant_id = request.headers.get(config.tenant_header, "default")
        return get_arena(tenant_id).report()

    if config.enable_dashboard:
        from fastapi.responses import HTMLResponse
        from .dashboard import DASHBOARD_HTML

        @app.get("/arena/live")
        def arena_live(request: Request):
            tenant_id = request.headers.get(config.tenant_header, "default")
            return get_arena(tenant_id).live_snapshot()

        @app.get("/dashboard", response_class=HTMLResponse)
        def dashboard():
            return DASHBOARD_HTML

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        prompt = _extract_prompt(messages)
        tenant_id = request.headers.get(config.tenant_header, "default")
        bypass = "no-store" in request.headers.get("cache-control", "").lower() or bool(body.get("tools"))

        if not prompt or bypass:
            return await _forward_upstream(config, request, body)

        arena = get_arena(tenant_id)
        decisions, primary = arena.prepare(prompt)

        # In active mode, serve cache hits immediately without calling upstream LLM
        if (
            config.mode == "active"
            and primary.action == "cache"
            and primary.cached_entry is not None
        ):
            arena.record(
                prompt=prompt,
                decisions=decisions,
                served_from_cache=True,
                prompt_tokens=primary.cached_entry.prompt_tokens,
                completion_tokens=primary.cached_entry.completion_tokens,
            )
            headers = {
                "X-Semcache-Status": "EXACT_HIT" if primary.exact_hit else "HIT",
                "X-Semcache-Mode": config.mode,
                "X-Semcache-Policy": config.active_policy,
                "X-Semcache-Arm": str(primary.arm),
                "X-Semcache-Distance": f"{primary.distance:.4f}",
                "X-Semcache-Lookup-Ms": f"{primary.lookup_ms:.2f}",
            }
            return JSONResponse(content=primary.cached_entry.response_payload, headers=headers)

        # Shadow mode OR active-mode cache miss: call upstream LLM
        upstream_resp = await _forward_upstream(config, request, body, raw_dict=True)
        usage = upstream_resp.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        resp_text = _extract_response_text(upstream_resp)

        arena.record(
            prompt=prompt,
            decisions=decisions,
            served_from_cache=False,
            response_payload=upstream_resp,
            response_text=resp_text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

        would_hit = primary.action == "cache"
        status = (
            ("SHADOW_EXACT_HIT" if primary.exact_hit else "SHADOW_HIT")
            if config.mode == "shadow" and would_hit
            else ("SHADOW_MISS" if config.mode == "shadow" else "MISS")
        )
        headers = {
            "X-Semcache-Status": status,
            "X-Semcache-Mode": config.mode,
            "X-Semcache-Policy": config.active_policy,
            "X-Semcache-Arm": str(primary.arm),
            "X-Semcache-Distance": f"{primary.distance:.4f}",
            "X-Semcache-Lookup-Ms": f"{primary.lookup_ms:.2f}",
        }
        return JSONResponse(content=upstream_resp, headers=headers)

    async def _forward_upstream(
        cfg: ProxyConfig,
        request: Request,
        body: dict[str, Any],
        raw_dict: bool = False,
    ):
        url = cfg.upstream_url.rstrip("/") + "/chat/completions"
        auth = request.headers.get("authorization")
        if not auth and cfg.upstream_api_key:
            auth = f"Bearer {cfg.upstream_api_key}"
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = auth

        try:
            async with httpx.AsyncClient(timeout=cfg.request_timeout_s) as client:
                resp = await client.post(url, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Upstream LLM timed out after {cfg.request_timeout_s}s at {url}: {exc}",
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Could not reach upstream LLM at {url}: {exc}",
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        data = resp.json()
        return data if raw_dict else JSONResponse(content=data)

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="semcache OpenAI-compatible proxy with Shadow Arena")
    parser.add_argument("--mode", choices=["shadow", "active"], default="shadow")
    parser.add_argument("--active-policy", choices=["clcb", "gdsf", "slru", "lfu", "lru", "naive", "exact"], default="clcb")
    parser.add_argument("--policies", default="clcb,gdsf,slru,lfu,lru,naive,exact", help="Comma-separated policies to track in shadow arena")
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--max-memory-mb", type=float, default=None, help="Optional RAM byte cap in MB")
    parser.add_argument("--max-clusters", type=int, default=1024)
    parser.add_argument("--merge-threshold", type=float, default=0.20)
    parser.add_argument("--baseline-threshold", type=float, default=0.25)
    parser.add_argument("--bonus-scale", type=float, default=0.1)
    parser.add_argument("--decay", type=float, default=0.995)
    parser.add_argument("--max-dist", type=float, default=0.30)
    parser.add_argument("--ttl-seconds", type=float, default=None)
    parser.add_argument("--input-per-1m", type=float, default=2.50)
    parser.add_argument("--output-per-1m", type=float, default=10.00)
    parser.add_argument("--upstream", default=os.environ.get("SEMCACHE_UPSTREAM_URL", "https://api.openai.com/v1"))
    parser.add_argument("--encoder", choices=list_encoders(), default="transformers")
    parser.add_argument("--encoder-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=180.0, help="Upstream LLM timeout in seconds")
    parser.add_argument("--dashboard", action="store_true", help="Serve live monitoring webpage at /dashboard")
    args = parser.parse_args()

    cfg = ProxyConfig(
        mode=args.mode,
        active_policy=args.active_policy,
        policies=[p.strip() for p in args.policies.split(",") if p.strip()],
        k=args.k,
        max_memory_mb=args.max_memory_mb,
        max_clusters=args.max_clusters,
        merge_threshold=args.merge_threshold,
        baseline_threshold=args.baseline_threshold,
        bonus_scale=args.bonus_scale,
        decay=args.decay,
        max_dist=args.max_dist,
        ttl_seconds=args.ttl_seconds,
        input_per_1m_usd=args.input_per_1m,
        output_per_1m_usd=args.output_per_1m,
        upstream_url=args.upstream,
        upstream_api_key=os.environ.get("OPENAI_API_KEY", ""),
        request_timeout_s=args.timeout,
        encoder_name=args.encoder,
        encoder_model=args.encoder_model,
        host=args.host,
        port=args.port,
        enable_dashboard=args.dashboard,
    )
    if cfg.enable_dashboard:
        print(f"Shadow Arena dashboard enabled at http://{cfg.host}:{cfg.port}/dashboard")
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
