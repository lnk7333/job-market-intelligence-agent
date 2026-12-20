"""Unit tests for Pydantic domain models and validation rules."""

import pytest
from pydantic import ValidationError

from src.models import (
    ExtractedJobMetadata,
    GapAnalysisResult,
    JobPosting,
    RawJobPosting,
)


def test_job_posting_normalizes_and_deduplicates_tech_stack() -> None:
    job = JobPosting(
        job_id="remotive:101",
        source="remotive",
        title="Junior Python Developer",
        company="Acme Labs",
        url="https://example.com/jobs/101",
        is_remote=True,
        experience_level="junior",
        tech_stack=["  Python  ", "python", "FastAPI", "", "  ", "Docker", "DOCKER"],
        visa_sponsorship=None,
        location_restrictions="  Worldwide  ",
        summary="Build backend APIs in Python and FastAPI. Collaborate with an international remote team.",
    )

    assert job.tech_stack == ["Python", "FastAPI", "Docker"]
    assert job.location_restrictions == "Worldwide"


def test_job_posting_rejects_invalid_experience_level() -> None:
    with pytest.raises(ValidationError):
        JobPosting(
            job_id="remotive:102",
            title="AI Ninja",
            company="Stealth Co",
            url="https://example.com/jobs/102",
            is_remote=True,
            experience_level="wizard",  # type: ignore[arg-type]
            summary="Not a valid experience level.",
        )


def test_from_raw_and_extracted_preserves_authoritative_fields() -> None:
    raw = RawJobPosting(
        job_id="arbeitnow:junior-ml-42",
        source="arbeitnow",
        title="Junior Machine Learning Engineer",
        company="EuroAI GmbH",
        url="https://www.arbeitnow.com/jobs/junior-ml-42",
        raw_location="Berlin / Remote",
        is_remote_hint=True,
        tags=["python", "ml"],
        clean_description="Work on Python ML services remotely with visa support available.",
    )
    extracted = ExtractedJobMetadata(
        is_remote=True,
        experience_level="junior",
        tech_stack=["Python", "PyTorch", "python"],
        visa_sponsorship=True,
        location_restrictions="   ",
        summary="Develop and deploy Python ML models. Remote-friendly with visa sponsorship.",
    )

    merged = JobPosting.from_raw_and_extracted(raw, extracted)

    assert merged.job_id == "arbeitnow:junior-ml-42"
    assert merged.source == "arbeitnow"
    assert merged.title == "Junior Machine Learning Engineer"
    assert merged.company == "EuroAI GmbH"
    assert merged.url == "https://www.arbeitnow.com/jobs/junior-ml-42"
    assert merged.tech_stack == ["Python", "PyTorch"]
    assert merged.visa_sponsorship is True
    assert merged.location_restrictions is None


def test_gap_analysis_result_enforces_fit_score_bounds() -> None:
    valid = GapAnalysisResult(
        fit_score=84,
        matching_skills=["Python", "FastAPI"],
        missing_skills=["Kubernetes"],
        fit_rationale="Strong backend Python alignment with minor DevOps gap.",
        actionable_tip="Highlight your Docker containerization project and review basic Kubernetes pods.",
    )
    assert valid.fit_score == 84

    with pytest.raises(ValidationError):
        GapAnalysisResult(
            fit_score=150,
            matching_skills=[],
            missing_skills=[],
            fit_rationale="Out of bounds.",
            actionable_tip="Should fail validation.",
        )
