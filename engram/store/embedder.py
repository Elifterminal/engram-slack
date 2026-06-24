"""Embedding interface + a deterministic local hashing embedder.

The store talks only to :class:`Embedder`, so the embedding model is as
swappable as the LLM. The default :class:`HashingEmbedder` needs no model
files and no network: it hashes word n-grams into a fixed-width vector. It is
not semantically strong, but it is stable, fast, and gives lexical overlap a
meaningful cosine signal — enough to drive and test the retrieval path. Swap in
a real sentence-embedding model later without touching the store.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9'+#\-]+")


class Embedder(ABC):
    """Turns text into a unit-norm vector. Deterministic per implementation."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """Embed one string into a float32 vector of length ``dim``."""

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed many strings into a (len(texts), dim) matrix."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts])

    def name(self) -> str:
        return type(self).__name__


class HashingEmbedder(Embedder):
    """Hash word unigrams + bigrams into a fixed vector, then L2-normalise.

    Each token is hashed to a bucket and a sign; we accumulate signed,
    sublinear term weights. Bigrams add a little word-order signal so that
    "loves cats" and "cats loves" aren't identical. Output is unit-norm, so a
    dot product is cosine similarity.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        grams = list(tokens)
        grams += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]

        for gram in grams:
            bucket, sign = _bucket_and_sign(gram, self._dim)
            vec[bucket] += sign  # sublinear weighting applied below

        # Sublinear scaling damps repeated tokens, then L2-normalise.
        nz = vec != 0
        vec[nz] = np.sign(vec[nz]) * (1.0 + np.log1p(np.abs(vec[nz]) - 1.0 + 1e-9))
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def _bucket_and_sign(token: str, dim: int) -> tuple[int, float]:
    """Map a token to a (bucket, sign) pair via a stable hash."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    h = int.from_bytes(digest, "little")
    bucket = h % dim
    sign = 1.0 if (h >> 63) & 1 else -1.0
    return bucket, sign


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (0 if either is zero)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
