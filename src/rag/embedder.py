"""Gemini embedding client supporting asymmetric document/query retrieval."""

from __future__ import annotations

import math
from typing import Optional, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


class EmbedderProtocol(Protocol):
    """Interface implemented by GeminiEmbedder and deterministic offline test doubles."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings optimized for indexed documents (job postings)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate a vector embedding optimized for search queries (user resume)."""
        ...


def l2_normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit L2 length (recommended for truncated Matryoshka embeddings)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in {429, 500, 502, 503, 504}
    return False


class GeminiEmbedder:
    """Embeds job documents and resumes using Google's `gemini-embedding-001` model."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        batch_size: int = 50,
        client: Optional[genai.Client] = None,
    ) -> None:
        if not api_key and client is None:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiEmbedder. "
                "Add it to your .env file or pass a configured genai.Client."
            )
        self.model = model
        self.dimensions = dimensions
        self.batch_size = max(1, batch_size)
        self._client = client or genai.Client(api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        retry=retry_if_exception(_is_retryable_error),
    )
    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self._client.models.embed_content(
            model=self.model,
            contents=texts,
            config=genai_types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.dimensions,
            ),
        )
        embeddings = getattr(response, "embeddings", None) or []
        return [l2_normalize(list(item.values)) for item in embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed job postings using `RETRIEVAL_DOCUMENT` task type in batches."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a candidate resume using `RETRIEVAL_QUERY` task type."""
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        if not vectors:
            raise ValueError("Gemini returned no embedding vector for query text.")
        return vectors[0]
