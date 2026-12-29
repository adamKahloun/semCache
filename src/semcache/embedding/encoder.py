from __future__ import annotations

import hashlib
import os
import re
from typing import Callable, Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return vecs / norms


class TextEncoder(Protocol):
    """Protocol for encoders returning L2-normalized embeddings of shape (n, dim)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class CallableEncoder:
    """Wrap any user-provided `embedding_func(texts) -> array` (GPTCache-style)."""

    def __init__(self, func: Callable[[list[str]], np.ndarray]):
        self.func = func

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float64)
        vecs = np.asarray(self.func(texts), dtype=np.float64)
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        return _l2_normalize(vecs)


class HashEmbeddingEncoder:
    """
    Zero-dependency deterministic encoder using signed feature hashing over
    word unigrams + bigrams + char trigrams. Useful for offline smoke tests.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        tokens = _TOKEN_RE.findall(text.lower())
        feats = list(tokens)
        feats.extend(f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1))
        joined = " ".join(tokens)
        if len(joined) >= 3:
            feats.extend(f"c:{joined[i:i+3]}" for i in range(len(joined) - 2))
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self.dim
                sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
                out[row, idx] += sign
        return _l2_normalize(out)


class TransformersEncoder:
    """
    Mean-pooled sentence encoder backed by Hugging Face `transformers` + `torch`.
    Works out of the box without requiring `sentence-transformers`.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 128,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float64)
        torch = self._torch
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                output = self.model(**encoded)
                mask = (
                    encoded["attention_mask"]
                    .unsqueeze(-1)
                    .expand(output.last_hidden_state.size())
                    .float()
                )
                summed = torch.sum(output.last_hidden_state * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                chunks.append(pooled.cpu().numpy().astype(np.float64))
        return _l2_normalize(np.vstack(chunks))


class SentenceTransformersEncoder:
    """Optional wrapper for users with `sentence-transformers` installed."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float64)


class FastEmbedEncoder:
    """
    Lightweight ONNX Runtime CPU encoder via `fastembed` (no PyTorch required).
    Comparable to GPTCache's default ONNX embedding backend (~2-3 ms/query).
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float64)
        vecs = np.vstack(list(self.model.embed(texts))).astype(np.float64)
        return _l2_normalize(vecs)


class OpenAIEmbeddingEncoder:
    """
    Hosted or local OpenAI-compatible `/v1/embeddings` encoder (uses `httpx`).
    Works with OpenAI (`text-embedding-3-small`) or Ollama (`nomic-embed-text`).
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ):
        self.model_name = model_name
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout_s = timeout_s

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float64)
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model_name, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
        data.sort(key=lambda item: item["index"])
        vecs = np.asarray([item["embedding"] for item in data], dtype=np.float64)
        return _l2_normalize(vecs)
