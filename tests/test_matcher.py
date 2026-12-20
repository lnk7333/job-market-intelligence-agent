"""Unit tests for skill alias normalization, hash-cached resume skill extraction, and hybrid ranking."""

from __future__ import annotations

from pathlib import Path

from src.config import MatchingConfig
from src.models import JobPosting
from src.rag.matcher import (
    compute_skill_overlap,
    extract_or_load_resume_skills,
    normalize_skill,
    rank_hybrid_matches,
)


def _job(job_id: str, title: str, tech_stack: list[str]) -> JobPosting:
    return JobPosting(
        job_id=job_id,
        source="remotive",
        title=title,
        company="Acme",
        url=f"https://example.com/{job_id}",
        is_remote=True,
        experience_level="junior",
        tech_stack=tech_stack,
        summary="Build software systems.",
    )


def test_normalize_skill_maps_common_aliases() -> None:
    assert normalize_skill("Postgres") == "postgresql"
    assert normalize_skill("PostgreSQL") == "postgresql"
    assert normalize_skill("Node.js") == "nodejs"
    assert normalize_skill("K8s") == "kubernetes"
    assert normalize_skill("TS") == "typescript"


def test_compute_skill_overlap_matches_aliases_and_penalizes_empty_stack() -> None:
    score, matched, missing = compute_skill_overlap(
        job_tech_stack=["Python", "Postgres", "FastAPI", "Kubernetes"],
        resume_skills=["python3", "PostgreSQL", "Docker"],
        resume_text="Built REST services using FastAPI and SQL.",
    )
    # Python, Postgres (alias), FastAPI (from resume text) match; Kubernetes missing -> 3/4 = 0.75
    assert score == 0.75
    assert matched == ["Python", "Postgres", "FastAPI"]
    assert missing == ["Kubernetes"]

    # Empty tech stack (e.g., non-coding ops role) gets 0.0 overlap
    empty_score, empty_matched, empty_missing = compute_skill_overlap([], ["Python"], "Python dev")
    assert empty_score == 0.0
    assert empty_matched == []
    assert empty_missing == []


def test_extract_or_load_resume_skills_uses_sha256_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "resume_skills_cache.json"
    calls = 0

    class CountingExtractor:
        def extract_skills(self, resume_text: str) -> list[str]:
            nonlocal calls
            calls += 1
            return ["Python", "FastAPI", "Docker"]

    extractor = CountingExtractor()
    resume_v1 = "Junior dev skilled in Python, FastAPI, Docker."

    skills1, hit1 = extract_or_load_resume_skills(resume_v1, cache_file, extractor)
    assert hit1 is False
    assert calls == 1
    assert skills1 == ["Python", "FastAPI", "Docker"]

    # Second call with identical resume must hit cache with 0 LLM calls
    skills2, hit2 = extract_or_load_resume_skills(resume_v1, cache_file, extractor)
    assert hit2 is True
    assert calls == 1
    assert skills2 == skills1

    # Editing the resume invalidates the hash and calls extractor again
    skills3, hit3 = extract_or_load_resume_skills(resume_v1 + " Plus SQL.", cache_file, extractor)
    assert hit3 is False
    assert calls == 2


def test_rank_hybrid_matches_combines_scores_filters_thresholds_and_skips_alerted() -> None:
    config = MatchingConfig(
        semantic_weight=0.65,
        skill_overlap_weight=0.35,
        min_semantic_score=0.50,
        min_hybrid_score=0.55,
        top_n_alerts=5,
    )
    candidates = [
        # High semantic (0.62) + NO tech stack -> 0.65*0.62 + 0 = 0.403 -> DROPPED (< 0.55)!
        (_job("remoteok:ops", "Data Ctr Operations Support", []), 0.62),
        # Good semantic (0.72) + 3/4 skills (0.75) -> 0.468 + 0.2625 = 0.7305 -> #1!
        (_job("remotive:py", "Junior AI Backend Engineer", ["Python", "FastAPI", "Docker", "AWS"]), 0.72),
        # Already alerted -> SKIPPED!
        (_job("remotive:old", "Already Sent Job", ["Python", "FastAPI"]), 0.90),
        # Moderate semantic (0.74) + 1/4 skills (0.25) -> 0.481 + 0.0875 = 0.5685 -> #2!
        (_job("remotive:fe", "Junior Fullstack Dev", ["Python", "Vue.js", "PHP", "Ruby"]), 0.74),
    ]

    matches = rank_hybrid_matches(
        semantic_candidates=candidates,
        resume_text="Python FastAPI Docker developer.",
        resume_skills=["Python", "FastAPI", "Docker"],
        config=config,
        already_alerted_ids={"remotive:old"},
    )

    assert [m.job.job_id for m in matches] == ["remotive:py", "remotive:fe"]
    assert matches[0].hybrid_score > matches[1].hybrid_score
    assert matches[0].matched_skills == ["Python", "FastAPI", "Docker"]
    assert matches[0].missing_skills_heuristic == ["AWS"]
