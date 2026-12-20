"""Offline unit tests for GeminiEmbedder normalization and ChromaDB JobVectorStore."""

from __future__ import annotations

import math
from pathlib import Path

from src.config import EligibilityConfig
from src.models import JobPosting
from src.rag.embedder import l2_normalize
from src.rag.store import JobVectorStore, build_where_filter


class FakeKeywordEmbedder:
    """Deterministic 4-D embedder mapping tech themes to orthogonal semantic axes.

    Axes: [python/ai, frontend/js, php/wordpress, general/backend]
    """

    def _vectorize(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [
            float(sum(lower.count(k) for k in ("python", "fastapi", "ai", "llm", "rag", "ml", "chromadb"))),
            float(sum(lower.count(k) for k in ("react", "typescript", "next.js", "css", "frontend"))),
            float(sum(lower.count(k) for k in ("wordpress", "php", "joomla", "theme"))),
            float(sum(lower.count(k) for k in ("docker", "sql", "api", "backend", "postgres"))),
        ]
        if all(v == 0.0 for v in vec):
            vec = [0.25, 0.25, 0.25, 0.25]
        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)


def _make_job(
    job_id: str,
    title: str,
    *,
    is_remote: bool = True,
    experience_level: str = "junior",
    tech_stack: list[str] | None = None,
    visa_sponsorship: bool | None = None,
    location_restrictions: str | None = None,
    summary: str = "Build software.",
) -> JobPosting:
    return JobPosting(
        job_id=job_id,
        source="remotive",
        title=title,
        company="TestCo",
        url=f"https://example.com/{job_id}",
        is_remote=is_remote,
        experience_level=experience_level,  # type: ignore[arg-type]
        tech_stack=tech_stack or [],
        visa_sponsorship=visa_sponsorship,
        location_restrictions=location_restrictions,
        summary=summary,
    )


def test_l2_normalize_produces_unit_length_vector() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert math.isclose(normed[0], 0.6, rel_tol=1e-6)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-6)
    assert math.isclose(sum(v * v for v in normed), 1.0, rel_tol=1e-6)


def test_build_where_filter_handles_remote_and_visa_flag() -> None:
    strict = EligibilityConfig(
        require_remote=True,
        allow_visa_sponsored_non_remote=False,
        allowed_experience_levels=["intern", "junior"],
    )
    where_strict = build_where_filter(strict)
    assert where_strict == {
        "$and": [
            {"experience_level": {"$in": ["intern", "junior"]}},
            {"is_remote": {"$eq": True}},
        ]
    }

    with_visa = EligibilityConfig(
        require_remote=True,
        allow_visa_sponsored_non_remote=True,
        allowed_experience_levels=["intern", "junior"],
    )
    where_visa = build_where_filter(with_visa)
    assert "$or" in where_visa["$and"][1]  # type: ignore[index]


def test_vector_store_persists_filters_and_ranks_by_cosine_similarity(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_test"
    embedder = FakeKeywordEmbedder()
    store = JobVectorStore(persist_dir=db_dir, embedder=embedder)

    jobs = [
        _make_job(
            "remotive:py-ai",
            "Junior AI Python Engineer",
            is_remote=True,
            experience_level="junior",
            tech_stack=["Python", "FastAPI", "ChromaDB"],
            visa_sponsorship=None,
            location_restrictions="Worldwide",
            summary="Build Python FastAPI AI and RAG services.",
        ),
        _make_job(
            "remotive:wp",
            "Junior WordPress Developer",
            is_remote=True,
            experience_level="junior",
            tech_stack=["WordPress", "PHP"],
            visa_sponsorship=False,
            location_restrictions=None,
            summary="Develop WordPress PHP themes and plugins.",
        ),
        _make_job(
            "remotive:senior-py",
            "Senior AI Architect",
            is_remote=True,
            experience_level="senior",
            tech_stack=["Python", "LLM", "RAG"],
            summary="Lead Python AI architecture.",
        ),
        _make_job(
            "remotive:us-only",
            "Junior Python Intern",
            is_remote=True,
            experience_level="intern",
            tech_stack=["Python", "AI"],
            location_restrictions="USA Only",
            summary="Python AI internship restricted to US residents.",
        ),
        _make_job(
            "arbeitnow:visa-ok",
            "Junior Backend Python Developer",
            is_remote=False,
            experience_level="junior",
            tech_stack=["Python", "Docker", "PostgreSQL"],
            visa_sponsorship=True,
            location_restrictions="Berlin (Relocation + Visa)",
            summary="Build Python backend APIs with Docker and SQL.",
        ),
        _make_job(
            "arbeitnow:onsite-novisa",
            "Junior Python Developer",
            is_remote=False,
            experience_level="junior",
            tech_stack=["Python"],
            visa_sponsorship=False,
            location_restrictions="Munich On-site",
            summary="On-site Python role without visa sponsorship.",
        ),
    ]

    assert store.upsert_jobs(jobs) == 6
    assert store.count() == 6

    # Re-open from disk to prove PersistentClient serialization works cleanly without custom EF errors
    reopened = JobVectorStore(persist_dir=db_dir, embedder=embedder)
    assert reopened.count() == 6

    eligibility = EligibilityConfig(
        require_remote=True,
        allow_visa_sponsored_non_remote=True,
        allowed_experience_levels=["intern", "junior", "unknown"],
        excluded_location_patterns=["usa only", "us only"],
    )
    resume = "CS graduate focused on Python, FastAPI, AI, LLM, RAG, and ChromaDB applications."
    results = reopened.query_jobs(resume_text=resume, eligibility=eligibility, n_results=10)

    returned_ids = [job.job_id for job, _ in results]
    # Senior, USA-only, and onsite-without-visa must be filtered out; visa-sponsored onsite stays!
    assert "remotive:senior-py" not in returned_ids
    assert "remotive:us-only" not in returned_ids
    assert "arbeitnow:onsite-novisa" not in returned_ids
    assert returned_ids == ["remotive:py-ai", "arbeitnow:visa-ok", "remotive:wp"]

    # Python/AI job must outrank WordPress/PHP job!
    assert results[0][1] > results[-1][1]

    # Verify round-trip metadata fidelity (lists + Optional[bool] None)
    top_job = results[0][0]
    assert top_job.tech_stack == ["Python", "FastAPI", "ChromaDB"]
    assert top_job.visa_sponsorship is None
    assert top_job.location_restrictions == "Worldwide"
