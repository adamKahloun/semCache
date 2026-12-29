# semcache

**Cache similar LLM prompts instead of paying for them twice—and test which caching strategy works best on your own traffic before turning it on.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![semcache Shadow Arena dashboard](docs/dashboard.jpg)

---

## Why `semcache`?

Most LLM apps repeat the same questions in slightly different words (*"Where is my card?"* vs. *"My card hasn't arrived yet"*). Exact-match caching misses these paraphrases.

`semcache` turns prompts into embeddings, groups similar ones together, and reuses cached answers when safe. Unlike simple semantic caches that lock you into one threshold and basic eviction, `semcache` gives you:

- **Safe evaluation before rollout:** Test multiple caching strategies in the background while every user request still goes to your real LLM.
- **Fail-open integration:** Wrap your existing OpenAI client in one line. If anything goes wrong inside the cache, the request falls back straight to OpenAI.
- **7 built-in caching strategies:** Compare cost-aware, frequency-based, recency-based, and exact-match baselines side-by-side.
- **Real memory limits:** Cap cache usage in megabytes (`--max-memory-mb`), not just entry counts.
- **Pluggable embeddings:** Use local models, ONNX Runtime, OpenAI/Ollama embedding APIs, or your own function.

---

## How Shadow Mode Works

Choosing a semantic cache policy by guessing is risky: too aggressive and you risk serving the wrong answer; too conservative and you barely save tokens.

In **shadow mode** (`mode="shadow"`):
1. **Every request still goes to your real LLM**, so users are never affected.
2. **All selected algorithms run in the background** against the same prompts, embeddings, and token counts, each with its own bounded cache.
3. **Every would-be hit is graded** against the fresh LLM response (answer similarity, tokens saved, estimated cost at your configured pricing, eviction count, and lookup time).
4. **Pick the winner** from the live dashboard (`/dashboard`) or `arena.report()`, then switch to `mode="active"`.

---

## Install

```bash
git clone <https://github.com/adamKahloun/semCache.git>
cd semcache

# Core library (numpy only)
pip install -e .

# With local neural embeddings (PyTorch + all-MiniLM-L6-v2)
pip install -e ".[embeddings]"

# Full setup: embeddings + optional HTTP proxy + live dashboard
pip install -e ".[proxy,embeddings]"
```

---

## Quick Start

### Option 1: Wrap your OpenAI client (recommended)

No separate server and no changes to `OPENAI_BASE_URL`. Streaming and tool-calling requests automatically bypass the cache.

```python
from openai import OpenAI
import semcache

# 1. Wrap your existing OpenAI client (defaults to safe shadow mode)
client = OpenAI()
client = semcache.wrap(client)  # <-- only line you need to add

# 2. Call OpenAI exactly like before
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Where is my new card?"}],
)

# 3. See which caching strategy performed best on your traffic
report = client.semcache_arena.report()
print("Recommended:", report["recommended_policy"])
for row in report["leaderboard"]:
    print(f"  {row['policy']:<6} hit={row['hit_rate_pct']}%  tokens_saved={row['tokens_saved']}")

# 4. When ready, enable caching:
# client = semcache.wrap(OpenAI(), mode="active", active_policy="clcb", max_memory_mb=128)
```

Once you pick a winning strategy, switch `mode="active"` and optionally set `max_memory_mb=128`.

### Option 2: Try the interactive demo (no API key needed)

```bash
semcache-arena --demo
```

Open **`http://127.0.0.1:8000/dashboard`** to watch all 7 strategies compete live on sample customer-support questions.

### Option 3: Evaluate your own prompts or run as a proxy

**Evaluate a prompt file** (`.txt` one prompt per line, or `.jsonl` with `{"prompt": "..."}`):
```bash
semcache-arena --queries prompts.txt --upstream https://api.openai.com/v1 --model gpt-4o-mini --api-key $OPENAI_API_KEY --dashboard
```

**Run as a standalone HTTP proxy** (useful for non-Python or multi-service setups):
```bash
export OPENAI_API_KEY="sk-..."
semcache-proxy --mode shadow --dashboard
```
Point OpenAI-compatible clients at `http://localhost:8000/v1`, or pass `--upstream http://localhost:11434/v1` to use a local Ollama server.

---

## Available Caching Strategies

| Name | Strategy | Good For |
|---|---|---|
| `clcb` | Bandit-based, cost- & drift-aware with low cache churn | Workloads with varied token costs or shifting topics |
| `gdsf` | GreedyDual-Size-Frequency (`age + frequency × cost`) | Cost-aware caching without bandit tuning |
| `slru` | Segmented LRU (probationary + protected queues) | Filtering out one-off prompts while adapting to change |
| `lfu` | Least Frequently Used | Stable workloads where popular topics repeat |
| `lru` | Least Recently Used | General recency-based caching |
| `naive` | First In, First Out (FIFO) | Simple baseline |
| `exact` | Exact match only (no semantic matching) | Zero-mismatch baseline for measuring semantic gain |

To add your own strategy, subclass `CachePolicy` and decorate it with `@register_policy("name")`.

## Available Embedding Backends

By default, `semcache` uses **`transformers`** with **`sentence-transformers/all-MiniLM-L6-v2`** running locally on CPU (good paraphrase accuracy, zero API cost). You can swap backends anytime:

| Name | Library | Notes |
|---|---|---|
| `transformers` *(default)* | PyTorch + Hugging Face | `sentence-transformers/all-MiniLM-L6-v2` (local CPU) |
| `fastembed` | ONNX Runtime (`pip install -e ".[fastembed]"`) | `BAAI/bge-small-en-v1.5` (fast local CPU, no PyTorch) |
| `openai` | Any `/v1/embeddings` API | Works with OpenAI or Ollama (`nomic-embed-text`) |
| `sentence_transformers` | `sentence-transformers` | Optional wrapper |
| `hash` | Pure NumPy | Lightweight offline testing |

### How to change the embedding backend

**In Python (`semcache.wrap`):**
```python
# Switch to ONNX Runtime (fast CPU, no PyTorch needed)
client = semcache.wrap(OpenAI(), encoder="fastembed", encoder_model="BAAI/bge-small-en-v1.5")

# Switch to hosted OpenAI embeddings
client = semcache.wrap(OpenAI(), encoder="openai", encoder_model="text-embedding-3-small")

# Or pass your own custom embedding function (takes list[str], returns array of vectors)
client = semcache.wrap(OpenAI(), encoder=my_embedding_function)
```

**On the CLI (`semcache-arena` / `semcache-proxy`):**
```bash
semcache-proxy --encoder fastembed --encoder-model BAAI/bge-small-en-v1.5 --dashboard
semcache-arena --encoder openai --encoder-model text-embedding-3-small --dashboard
```

---

## Memory Sizing & Defaults

Each cached entry (prompt, response, and embedding) takes roughly **5–8 KB** of RAM (`1,000` entries ≈ `6–8 MB`, `10,000` entries ≈ `60–80 MB`).

- **Default for `semcache.wrap()` & `semcache-proxy`:** `k = 1000` entries (~6–8 MB RAM), `max_clusters = 1024`, `max_memory_mb = None` (no byte cap unless you set one).
- **Default for `semcache-arena`:** `k = 24` entries so eviction policies visibly compete during evaluation.

Pass `--max-memory-mb` (or `max_memory_mb=128` in `semcache.wrap`) to cap actual RAM usage in bytes, or `--k` to cap entry count directly.

Dollar figures shown in reports and the dashboard are **estimates** calculated from your configured token prices (`--input-per-1m` / `--output-per-1m`, defaulting to `$2.50 / 1M` input and `$10.00 / 1M` output). Token counts, hit rates, evictions, and lookup latencies are pricing-independent.

---

## Reference & License

Implements algorithms from **arXiv:2508.07675** (*"Semantic Caching for Low-Cost LLM Serving: From Offline Learning to Online Adaptation"*).

Licensed under the [MIT License](LICENSE).
