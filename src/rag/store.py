"""Persistent ChromaDB vector store for job indexing and metadata-filtered semantic search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import chromadb

from src.config import EligibilityConfig
from src.models import JobPosting
from src.rag.embedder import EmbedderProtocol


def build_job_document(job: JobPosting) -> str:
    """Create a retrieval-optimized plain-text representation of a JobPosting."""
    stack = ", ".join(job.tech_stack) if job.tech_stack else "Not specified"
    location = job.location_restrictions or ("Remote" if job.is_remote else "On-site")
    return (
        f"Role: {job.title} at {job.company}\n"
        f"Experience Level: {job.experience_level}\n"
        f"Remote: {'Yes' if job.is_remote else 'No'} ({location})\n"
        f"Tech Stack: {stack}\n"
        f"Summary: {job.summary}"
    )


def _encode_visa_status(value: Optional[bool]) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "unknown"


def _decode_visa_status(value: Any) -> Optional[bool]:
    if value == "true" or value is True:
        return True
    if value == "false" or value is False:
        return False
    return None


def _job_to_metadata(job: JobPosting) -> dict[str, Any]:
    """Convert a JobPosting into ChromaDB-safe scalar metadata (str, int, float, bool only)."""
    return {
        "job_id": job.job_id,
        "source": job.source,
        "title": job.title,
        "company": job.company,
        "url": job.url,
        "is_remote": bool(job.is_remote),
        "experience_level": job.experience_level,
        "tech_stack_json": json.dumps(job.tech_stack),
        "visa_sponsorship_status": _encode_visa_status(job.visa_sponsorship),
        "location_restrictions": job.location_restrictions or "",
        "summary": job.summary,
    }


def _metadata_to_job(meta: dict[str, Any]) -> JobPosting:
    """Reconstruct a validated JobPosting from ChromaDB scalar metadata."""
    raw_stack = meta.get("tech_stack_json", "[]")
    try:
        tech_stack = json.loads(raw_stack) if isinstance(raw_stack, str) else []
    except json.JSONDecodeError:
        tech_stack = []

    loc = str(meta.get("location_restrictions") or "").strip() or None
    return JobPosting(
        job_id=str(meta["job_id"]),
        source=str(meta.get("source", "unknown")),
        title=str(meta["title"]),
        company=str(meta["company"]),
        url=str(meta["url"]),
        is_remote=bool(meta["is_remote"]),
        experience_level=meta["experience_level"],
        tech_stack=tech_stack,
        visa_sponsorship=_decode_visa_status(meta.get("visa_sponsorship_status")),
        location_restrictions=loc,
        summary=str(meta["summary"]),
    )


def build_where_filter(eligibility: EligibilityConfig) -> Optional[dict[str, Any]]:
    """Translate EligibilityConfig into a ChromaDB `where` filter expression."""
    clauses: list[dict[str, Any]] = []

    if eligibility.allowed_experience_levels:
        clauses.append({"experience_level": {"$in": list(eligibility.allowed_experience_levels)}})

    if eligibility.require_remote:
        if eligibility.allow_visa_sponsored_non_remote:
            clauses.append(
                {
                    "$or": [
                        {"is_remote": {"$eq": True}},
                        {"visa_sponsorship_status": {"$eq": "true"}},
                    ]
                }
            )
        else:
            clauses.append({"is_remote": {"$eq": True}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _is_location_excluded(job: JobPosting, excluded_patterns: list[str]) -> bool:
    """Return True if a job's location_restrictions matches any excluded region pattern."""
    if not job.location_restrictions or not excluded_patterns:
        return False
    loc_lower = job.location_restrictions.lower()
    return any(pattern.strip().lower() in loc_lower for pattern in excluded_patterns if pattern.strip())


class JobVectorStore:
    """ChromaDB wrapper storing extracted JobPostings with explicit Gemini embeddings."""

    def __init__(
        self,
        persist_dir: Path,
        embedder: EmbedderProtocol,
        collection_name: str = "job_postings",
        client: Optional[chromadb.ClientAPI] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.embedder = embedder
        self.collection_name = collection_name

        if client is not None:
            self._client = client
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))

        # embedding_function=None ensures Chroma uses our explicit asymmetric Gemini vectors
        # and never downloads local ONNX models or fails custom-function serialization.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def count(self) -> int:
        """Return total number of indexed job postings."""
        return int(self._collection.count())

    def upsert_jobs(self, jobs: list[JobPosting]) -> int:
        """Embed and idempotently upsert JobPostings into ChromaDB. Returns count upserted."""
        if not jobs:
            return 0

        documents = [build_job_document(job) for job in jobs]
        embeddings = self.embedder.embed_documents(documents)
        ids = [job.job_id for job in jobs]
        metadatas = [_job_to_metadata(job) for job in jobs]

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(jobs)

    def query_jobs(
        self,
        resume_text: str,
        eligibility: Optional[EligibilityConfig] = None,
        n_results: int = 10,
        min_semantic_score: float = 0.0,
    ) -> list[tuple[JobPosting, float]]:
        """Run metadata-filtered semantic search against the indexed jobs.

        Returns a list of `(JobPosting, semantic_score)` pairs sorted highest-first,
        where `semantic_score = 1.0 - cosine_distance` in `[0.0, 1.0]`.
        """
        total = self.count()
        if total == 0 or not resume_text.strip():
            return []

        where_filter = build_where_filter(eligibility) if eligibility is not None else None
        query_embedding = self.embedder.embed_query(resume_text)
        fetch_k = min(max(n_results * 3, 20), total)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": fetch_k,
            "include": ["metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        raw_results = self._collection.query(**query_kwargs)
        metadatas = (raw_results.get("metadatas") or [[]])[0]
        distances = (raw_results.get("distances") or [[]])[0]

        excluded_patterns = eligibility.excluded_location_patterns if eligibility else []
        matches: list[tuple[JobPosting, float]] = []

        for meta, dist in zip(metadatas, distances):
            if not meta:
                continue
            job = _metadata_to_job(meta)
            if _is_location_excluded(job, excluded_patterns):
                continue
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            if similarity < min_semantic_score:
                continue
            matches.append((job, round(similarity, 4)))

        matches.sort(key=lambda pair: pair[1], reverse=True)
        return matches[:n_results]
