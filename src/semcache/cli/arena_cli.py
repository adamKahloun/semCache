"""
One-command Shadow Arena CLI (`semcache-arena`).

Examples:
  # Instant offline demo with live dashboard (no API key or Ollama needed)
  semcache-arena --demo

  # Real local Ollama model in one command
  semcache-arena --upstream http://localhost:11434/v1 --model qwen2.5:0.5b --dashboard

  # Your own prompts (.txt one per line, or .jsonl with {"prompt": "..."})
  semcache-arena --queries my_prompts.txt --upstream http://localhost:11434/v1 --model qwen2.5:0.5b --dashboard
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from semcache.embedding import create_encoder, list_encoders
from semcache.proxy import DASHBOARD_HTML, ProxyConfig, ShadowArena


def load_user_queries(path: Path) -> list[tuple[str, int, str]]:
    """Load prompts from a .txt (one per line) or .jsonl ({"prompt": ...}) file."""
    out: list[tuple[str, int, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if path.suffix.lower() == ".jsonl":
                row = json.loads(line)
                prompt = str(row.get("prompt") or row.get("text") or "").strip()
                intent = str(row.get("intent") or "custom")
            else:
                prompt = line
                intent = "custom"
            if prompt:
                out.append((prompt, i, intent))
    if not out:
        raise ValueError(f"No queries found in {path}")
    return out


def build_demo_stream(n_queries: int, drift: bool, seed: int) -> list[tuple[str, int, str]]:
    """
    Build a Zipf-skewed stream of real `PolyAI/banking77` queries if available,
    falling back to a built-in customer-support prompt pool for offline demos.
    """
    rng = np.random.default_rng(seed)
    try:
        from datasets import load_dataset

        ds = load_dataset("PolyAI/banking77", split="test")
        label_names = ds.features["label"].names
        by_intent: dict[int, list[str]] = defaultdict(list)
        for row in ds:
            by_intent[int(row["label"])].append(str(row["text"]))
        intent_ids = sorted(by_intent.keys())
    except Exception:
        label_names = [
            "card_arrival", "lost_or_stolen_card", "pending_transfer", "failed_transfer",
            "cash_withdrawal_charge", "refund_not_showing", "pin_blocked", "activate_my_card",
            "exchange_rate", "apple_pay_top_up", "dispute_charge", "close_account",
        ]
        by_intent = {
            i: [
                f"Where can I get help with {name.replace('_', ' ')}?",
                f"I have a question about {name.replace('_', ' ')}",
                f"Why is there an issue with {name.replace('_', ' ')}?",
                f"How do I resolve {name.replace('_', ' ')}?",
            ]
            for i, name in enumerate(label_names)
        }
        intent_ids = list(range(len(label_names)))

    ranks = np.arange(1, len(intent_ids) + 1)
    p1 = 1.0 / (ranks ** 1.15)
    p1 /= p1.sum()
    p2 = p1[::-1].copy()

    shuffled_intents = rng.permutation(intent_ids)
    half = n_queries // 2
    stream: list[tuple[str, int, str]] = []
    for t in range(n_queries):
        probs = p2 if (drift and t >= half) else p1
        intent_id = int(rng.choice(shuffled_intents, p=probs))
        pool = by_intent[intent_id]
        prompt = pool[int(rng.integers(0, len(pool)))]
        stream.append((prompt, intent_id, label_names[intent_id]))
    return stream


def start_dashboard_server(arena: ShadowArena, host: str, port: int) -> ThreadingHTTPServer:
    """Serve DASHBOARD_HTML and /arena/live in a background daemon thread."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.startswith("/arena/live"):
                body = json.dumps(arena.live_snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/arena"):
                body = json.dumps(arena.report()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/", "/dashboard"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command semantic caching Shadow Arena")
    parser.add_argument("--demo", action="store_true", help="Zero-setup offline demo with live dashboard")
    parser.add_argument("--queries", default=None, help="Optional .txt or .jsonl file of user prompts")
    parser.add_argument("--n-queries", type=int, default=100)
    parser.add_argument("--mode", choices=["active", "shadow"], default="active")
    parser.add_argument("--active-policy", default="clcb")
    parser.add_argument("--policies", default="clcb,gdsf,slru,lfu,lru,naive,exact")
    parser.add_argument("--upstream", default="http://localhost:11434/v1")
    parser.add_argument("--model", default="qwen2.5:0.5b")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--k", type=int, default=24)
    parser.add_argument("--max-memory-mb", type=float, default=None, help="Optional RAM byte cap in MB")
    parser.add_argument("--max-clusters", type=int, default=512)
    parser.add_argument("--merge-threshold", type=float, default=0.20)
    parser.add_argument("--baseline-threshold", type=float, default=0.25)
    parser.add_argument("--bonus-scale", type=float, default=0.1)
    parser.add_argument("--decay", type=float, default=0.995)
    parser.add_argument("--max-dist", type=float, default=0.30)
    parser.add_argument("--encoder", choices=list_encoders(), default="transformers")
    parser.add_argument("--encoder-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--drift", action="store_true", help="Flip topic popularity halfway through")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Mock LLM replies for instant testing")
    parser.add_argument("--delay-ms", type=float, default=0.0, help="Delay per query (ms) for watching the dashboard")
    parser.add_argument("--dashboard", action="store_true", help="Serve live dashboard at /dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.demo:
        args.dry_run = True
        args.dashboard = True
        args.drift = True
        if args.delay_ms == 0.0:
            args.delay_ms = 50.0
        if args.encoder == "transformers":
            args.encoder = "hash"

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
        upstream_url=args.upstream,
        upstream_api_key=args.api_key,
        request_timeout_s=args.timeout,
        encoder_name=args.encoder,
        encoder_model=args.encoder_model,
        host=args.host,
        port=args.port,
        enable_dashboard=args.dashboard,
    )

    encoder = (
        create_encoder("hash", dim=256)
        if cfg.encoder_name == "hash"
        else create_encoder(cfg.encoder_name, model_name=cfg.encoder_model)
    )
    arena = ShadowArena(cfg, encoder, tenant_id="default")

    server = None
    if args.dashboard:
        server = start_dashboard_server(arena, args.host, args.port)
        print(f"Live dashboard: http://{args.host}:{args.port}/dashboard")

    if args.queries:
        stream = load_user_queries(Path(args.queries))[: args.n_queries]
    else:
        stream = build_demo_stream(args.n_queries, drift=args.drift, seed=args.seed)

    print(
        f"Running {len(stream)} queries | mode={cfg.mode} | policies={cfg.policies} | "
        f"k={cfg.k} | encoder={cfg.encoder_name} | upstream={'dry-run' if args.dry_run else cfg.upstream_url}\n"
    )

    rng = np.random.default_rng(args.seed)
    url = cfg.upstream_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.upstream_api_key:
        headers["Authorization"] = f"Bearer {cfg.upstream_api_key}"

    client = None
    if not args.dry_run:
        import httpx

        client = httpx.Client(timeout=cfg.request_timeout_s)
    try:
        for i, (prompt, _, intent_name) in enumerate(stream, start=1):
            t0 = time.perf_counter()
            decisions, primary = arena.prepare(prompt)

            if cfg.mode == "active" and primary.action == "cache" and primary.cached_entry is not None:
                arena.record(
                    prompt=prompt,
                    decisions=decisions,
                    served_from_cache=True,
                    prompt_tokens=primary.cached_entry.prompt_tokens,
                    completion_tokens=primary.cached_entry.completion_tokens,
                )
                status = "EXACT_HIT" if primary.exact_hit else "HIT"
            else:
                if args.dry_run:
                    p_tok = max(8, len(prompt.split()) * 2)
                    c_tok = max(16, int(60 + rng.normal(0, 15)))
                    resp_text = f"Answer regarding {intent_name.replace('_', ' ')}."
                    payload = {
                        "choices": [{"message": {"content": resp_text}}],
                        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok},
                    }
                else:
                    assert client is not None
                    resp = client.post(
                        url,
                        headers=headers,
                        json={
                            "model": args.model,
                            "max_tokens": args.max_tokens,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    usage = payload.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens", 0))
                    c_tok = int(usage.get("completion_tokens", 0))
                    choices = payload.get("choices") or []
                    resp_text = str((choices[0].get("message") or {}).get("content") or "") if choices else ""

                arena.record(
                    prompt=prompt,
                    decisions=decisions,
                    served_from_cache=False,
                    response_payload=payload,
                    response_text=resp_text,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )
                status = (
                    ("SHADOW_EXACT_HIT" if primary.exact_hit else "SHADOW_HIT")
                    if cfg.mode == "shadow" and primary.action == "cache"
                    else ("SHADOW_MISS" if cfg.mode == "shadow" else "MISS")
                )

            ms = (time.perf_counter() - t0) * 1000.0
            print(f"[{i:>4}/{len(stream)}] {status:<16} dist={primary.distance:.3f} {ms:>7.1f}ms | {prompt[:60]}")
            if args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
    finally:
        if client is not None:
            client.close()

    rep = arena.report()
    print("\n=== Arena Leaderboard ===")
    header = f"{'Policy':<10} {'Hit%':>6} {'Saved/1k$':>10} {'TokSaved':>10} {'Cache':>7} {'Evict':>6} {'Sw#':>5} {'p50/p95 ms':>13}"
    print(header)
    print("-" * len(header))
    for r in rep["leaderboard"]:
        rec = " *" if r["policy"] == rep["recommended_policy"] else ""
        print(
            f"{r['policy']:<10} {r['hit_rate_pct']:5.1f}% ${r['est_saved_per_1k_usd']:>9.4f} "
            f"{r['tokens_saved']:>10,} {r['cache_size']:>3}/{r['capacity']:<3} "
            f"{r['evictions']:>6} {r['switches']:>5} "
            f"{r['lookup_p50_ms']:>5.1f}/{r['lookup_p95_ms']:<5.1f}{rec}"
        )
    print(f"\nRecommended policy: {rep['recommended_policy']} ({rep['recommendation_reason']})")

    if server is not None:
        server.shutdown()


if __name__ == "__main__":
    main()
