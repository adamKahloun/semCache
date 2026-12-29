# semcache

**A non-intrusive semantic cache and Shadow Arena for LLM applications.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20Compatible-black.svg)](https://platform.openai.com/docs/api-reference)

---

## What is `semcache`?

`semcache` reduces LLM API tokens and latency by caching answers to semantically similar queries—not just exact string duplicates. Unlike traditional caches locked to a single similarity threshold and `LRU`/`FIFO`, `semcache` includes **7 pluggable algorithms**, **byte-based RAM caps (`--max-memory-mb`)**, a **fail-open Python wrapper**, and a **Shadow Arena** that lets you compare every policy on your real traffic *before* serving cached answers to users.

```text
Your App
   │
   ▼
[Exact Hash Match] ──HIT──► Return cached reply (<1 ms)
   │ MISS
   ▼
[Embedding + Online Cluster]
   │
   ▼
[Policy: clcb | gdsf | slru | lfu | lru | naive | exact]
   │
   ├──HIT (active mode)──► Return cached reply (~5-12 ms)
   └──MISS (or shadow)───► Call LLM ──► Store & Update All Policies
                           (any cache error fails open to the real LLM)
```

---

## How Shadow Arena Works

Picking a semantic caching algorithm (and threshold) by guesswork is risky—too aggressive and users get wrong answers, too conservative and you save nothing. **Shadow Arena removes the guesswork:**

1. **Zero risk (`mode="shadow"`):** Every incoming request is still forwarded to your real LLM, so users *always* receive a real, uncached answer.
2. **Side-by-side competition:** In the background, all selected policies (`clcb`, `gdsf`, `slru`, `lfu`, `lru`, `naive`, `exact`) see the exact same stream of prompts, embeddings, and real token counts—each maintaining its own bounded cache.
3. **Real quality & cost grading:** Whenever a policy *would* have served a cache hit in shadow mode, `semcache` compares the **would-be cached response** against the **fresh LLM response** (`AnsSim`) and records:
   - **Hit rate & tokens saved** (pricing-independent)
   - **Est. USD saved / 1k queries** (using your configured token pricing)
   - **Cache churn** (`evictions` and `switches`)
   - **Lookup latency** (`p50` / `p95` ms)
4. **Pick a winner & switch:** Open `/dashboard` (or call `arena.report()`) to see the live leaderboard and recommended policy. When you trust the numbers, change one flag to **`mode="active"`**.

---

## Quick Install

```bash
git clone <https://github.com/adamKahloun/semCache.git>
cd semcache

# Core library only (numpy)
pip install -e .

# With local neural embeddings (PyTorch + MiniLM)
pip install -e ".[embeddings]"

# Full setup: embeddings + optional HTTP proxy + live dashboard
pip install -e ".[proxy,embeddings]"
```

---

## Quick Start

### 1. Recommended: Non-intrusive Python wrapper (GPTCache-style)

Wrap your existing OpenAI client in **one line**—no separate proxy server and no `OPENAI_BASE_URL` changes. If anything inside `semcache` fails, it **fails open** directly to your real OpenAI call so your app never breaks.

```python
from openai import OpenAI
import semcache

# Start in shadow mode (zero risk: every request still hits OpenAI)
client = semcache.wrap(OpenAI(), mode="shadow", active_policy="clcb")

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Where is my new card?"}],
)

# Inspect which algorithm wins on your real traffic
print(client.semcache_arena.report())
```

When you're happy with the numbers, switch `mode="active"` and set `max_memory_mb=128`. Streaming (`stream=True`) and tool/function calls automatically bypass the cache.

### 2. Try the 60-second demo (no API key required)

```bash
semcache-arena --demo
```

Open **`http://127.0.0.1:8000/dashboard`** to watch all 7 algorithms compete live on customer-support queries.

### 3. Optional: Benchmark your prompts or run as a proxy

- **One-command prompt evaluation** (supports `.txt` one-per-line or `.jsonl` with `{"prompt": "..."}`):
  ```bash
  semcache-arena --queries prompts.txt --upstream https://api.openai.com/v1 --model gpt-4o-mini --api-key $OPENAI_API_KEY --dashboard
  ```
- **Standalone HTTP proxy** (for non-Python or multi-service teams):
  ```bash
  export OPENAI_API_KEY="sk-..."
  semcache-proxy --mode shadow --dashboard
  ```
  Then point any OpenAI-compatible client at `http://localhost:8000/v1` and inspect `/dashboard` or `GET /arena`. *(For local Ollama, pass `--upstream http://localhost:11434/v1`.)*

---

## Modules

### Built-in Caching Policies (`--policies`)

| Policy | Description | Best For |
|---|---|---|
| `clcb` | **CLCB-SC-LS** (bandit cost-aware + drift decay + low switching) | Skewed token costs, traffic drift, minimal cache churn |
| `gdsf` | **GreedyDual-Size-Frequency** (`age + freq * cost`) | Strong cost-aware non-bandit baseline |
| `slru` | **Segmented LRU** (probationary + protected) | Blocking one-hit wonders while adapting to drift |
| `lfu` | **LFU** (least frequently used) | Stationary Zipf traffic |
| `lru` | **LRU** (least recently used) | Classic recency baseline |
| `naive` | **FIFO** (first in, first out) | Simple baseline |
| `exact` | **ExactOnly** (distance `= 0.0`) | Zero-mismatch floor to measure semantic gain |

Add a new policy in one file by subclassing `CachePolicy` and adding `@register_policy("my_policy")`—it automatically appears in `semcache.wrap`, `semcache-arena`, `semcache-proxy`, and `/dashboard`.

### Embedding Backends (`--encoder`)

| Backend | Library | Notes |
|---|---|---|
| `transformers` *(default)* | PyTorch + Hugging Face | `sentence-transformers/all-MiniLM-L6-v2` (~7–12 ms CPU) |
| `fastembed` | ONNX Runtime (`pip install -e ".[fastembed]"`) | `BAAI/bge-small-en-v1.5` (~2–3 ms CPU, no PyTorch) |
| `openai` | Any `/v1/embeddings` API | OpenAI `text-embedding-3-small` or Ollama `nomic-embed-text` |
| `sentence_transformers` | `sentence-transformers` | Optional wrapper |
| `hash` | Pure NumPy | Zero-dependency offline testing |

You can also pass any custom Python callable (`create_encoder(my_func)`).

---

## Memory Sizing (`--k` vs. `--max-memory-mb`)

Each cached entry (prompt + response + embedding vector) uses roughly **5–8 KB** of RAM:
- `1,000` entries ≈ **6–8 MB**
- `10,000` entries ≈ **60–80 MB**
- `100,000` entries ≈ **600–800 MB**

Use `--max-memory-mb 128` to cap actual memory usage in bytes (unlike entry-count-only caches), or `--k` to cap entry count directly.

---

## Benchmark Summary

`1,000` live `PolyAI/banking77` customer queries executed against local `SmolLM2-360M-Instruct` (`k=24`, `max_clusters=512`, mid-stream topic drift).

*Dollar figures below are **illustrative only**, computed from actual prompt/completion token counts priced at **`$2.50 / 1M` input and `$10.00 / 1M` output tokens** (GPT-4o-tier example; configurable via `--input-per-1m` / `--output-per-1m`). `Hit%`, `Mism%`, `TotalTok`, `Evictions`, and `Switches` are pricing-independent.*

| Policy | Hit% | Mism% | TotalTok | Est. Cost (`$2.50/$10 per 1M`) | AvgMs | Evictions | Switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CLCB-SC-LS (bs=0.1, md=0.30)`** | 30.0% | **1.0%** | 48,219 | \$0.2413 | 1,380 | **56** | **27** |
| `NaiveThreshold (0.25)` | 32.4% | 2.5% | 47,350 | \$0.2400 | 1,483 | 652 | 676 |
| `LRU (0.25)` | 35.6% | 2.0% | 45,000 | \$0.2270 | 1,130 | 620 | 644 |
| `LFU (0.25)` | 42.5% | 8.0% | 40,447 | \$0.2042 | 806 | 551 | 575 |

---

## Reference & License

Implements algorithms from **arXiv:2508.07675** (*"Semantic Caching for Low-Cost LLM Serving: From Offline Learning to Online Adaptation"*).

Released under the [MIT License](LICENSE).
