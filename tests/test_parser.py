"""Offline unit tests for Gemini structured extraction and batch fault tolerance."""

from __future__ import annotations

from types import SimpleNamespace

from src.extraction.parser import (
    GeminiJobExtractor,
    build_extraction_prompt,
    extract_job_postings,
)
from src.models import ExtractedJobMetadata, RawJobPosting


def _sample_raw_job(job_id: str = "remotive:1", title: str = "Junior Python Developer") -> RawJobPosting:
    return RawJobPosting(
        job_id=job_id,
        source="remotive",
        title=title,
        company="Acme Labs",
        url=f"https://example.com/jobs/{job_id.split(':')[-1]}",
        raw_location="Worldwide",
        is_remote_hint=True,
        tags=["python", "fastapi"],
        clean_description="Build Python and FastAPI microservices remotely from anywhere.",
    )


def test_build_extraction_prompt_truncates_huge_descriptions() -> None:
    raw = _sample_raw_job()
    raw.clean_description = "A" * 200
    prompt = build_extraction_prompt(raw, max_description_chars=50)
    assert "...[truncated]" in prompt
    assert "Job Title: Junior Python Developer" in prompt


def test_gemini_extractor_parses_json_text_fallback() -> None:
    fake_json = (
        '{"is_remote": true, "experience_level": "junior", '
        '"tech_stack": ["Python", "FastAPI", "python"], '
        '"visa_sponsorship": null, "location_restrictions": "Worldwide", '
        '"summary": "Build Python backend services. Collaborate with a distributed team."}'
    )

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(parsed=None, text=fake_json)

    fake_client = SimpleNamespace(models=FakeModels())
    extractor = GeminiJobExtractor(api_key="test-key", client=fake_client)  # type: ignore[arg-type]

    metadata = extractor.extract_metadata(_sample_raw_job())
    assert metadata.is_remote is True
    assert metadata.experience_level == "junior"
    assert metadata.tech_stack == ["Python", "FastAPI"]
    assert metadata.location_restrictions == "Worldwide"


def test_extract_job_postings_skips_malformed_job_without_crashing_batch() -> None:
    class PartiallyFailingExtractor:
        def extract_metadata(self, raw: RawJobPosting) -> ExtractedJobMetadata:
            if raw.job_id == "remotive:bad":
                raise ValueError("Simulated malformed LLM JSON")
            return ExtractedJobMetadata(
                is_remote=True,
                experience_level="intern",
                tech_stack=["Python", "Docker"],
                visa_sponsorship=None,
                location_restrictions="Worldwide",
                summary="Develop internal tools in Python. Work remotely with senior mentors.",
            )

    raw_jobs = [
        _sample_raw_job("remotive:good1", "Python Intern"),
        _sample_raw_job("remotive:bad", "Broken Job"),
        _sample_raw_job("remotive:good2", "AI Engineering Intern"),
    ]

    extracted, failed = extract_job_postings(raw_jobs, PartiallyFailingExtractor())

    assert failed == 1
    assert [j.job_id for j in extracted] == ["remotive:good1", "remotive:good2"]
    assert extracted[0].url == "https://example.com/jobs/good1"
    assert extracted[0].tech_stack == ["Python", "Docker"]
