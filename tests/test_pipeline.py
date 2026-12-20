"""End-to-end offline integration test proving full pipeline execution and zero-duplicate reruns."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from src.config import EligibilityConfig, MatchingConfig, PreFilterConfig, Settings, TargetProfile
from src.main import run_pipeline
from src.models import ExtractedJobMetadata, GapAnalysisResult, JobPosting, RawJobPosting
from src.rag.embedder import l2_normalize


class _DeterministicEmbedder:
    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        v = [
            float(sum(lower.count(k) for k in ("python", "fastapi", "ai", "rag", "docker", "chromadb"))),
            float(sum(lower.count(k) for k in ("support", "hardware", "datacenter", "peripheral"))),
            float(sum(lower.count(k) for k in ("php", "wordpress"))),
        ]
        if all(x == 0.0 for x in v):
            v = [0.3, 0.3, 0.3]
        return l2_normalize(v)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_end_to_end_pipeline_alerts_once_and_skips_duplicates_on_rerun(tmp_path: Path) -> None:
    extract_calls = 0
    skill_calls = 0
    gap_calls = 0
    discord_payloads: list[dict] = []

    class FakeExtractor:
        def extract_metadata(self, raw: RawJobPosting) -> ExtractedJobMetadata:
            nonlocal extract_calls
            extract_calls += 1
            if raw.job_id == "remotive:py-ai":
                return ExtractedJobMetadata(
                    is_remote=True,
                    experience_level="junior",
                    tech_stack=["Python", "FastAPI", "Docker", "Kubernetes"],
                    visa_sponsorship=True,
                    location_restrictions="Worldwide",
                    summary="Build Python FastAPI AI and RAG services with Docker.",
                )
            return ExtractedJobMetadata(
                is_remote=True,
                experience_level="junior",
                tech_stack=[],
                visa_sponsorship=None,
                location_restrictions="Worldwide",
                summary="Support hardware datacenter peripheral operations.",
            )

    class FakeSkillExtractor:
        def extract_skills(self, resume_text: str) -> list[str]:
            nonlocal skill_calls
            skill_calls += 1
            return ["Python", "FastAPI", "Docker", "ChromaDB"]

    class FakeGapAnalyzer:
        def analyze(self, job: JobPosting, resume_text: str) -> GapAnalysisResult:
            nonlocal gap_calls
            gap_calls += 1
            return GapAnalysisResult(
                fit_score=87,
                matching_skills=["Python", "FastAPI", "Docker"],
                missing_skills=["Kubernetes"],
                fit_rationale="Strong alignment with Python backend and RAG tooling.",
                actionable_tip="Highlight your containerized FastAPI project.",
            )

    def discord_handler(request: httpx.Request) -> httpx.Response:
        discord_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(204)

    raw_jobs = [
        RawJobPosting(
            job_id="remotive:py-ai",
            source="remotive",
            title="Junior AI Python Engineer",
            company="Acme AI",
            url="https://example.com/py-ai",
            raw_location="Worldwide",
            is_remote_hint=True,
            clean_description="Build Python FastAPI AI RAG APIs with Docker and Kubernetes.",
        ),
        RawJobPosting(
            job_id="remoteok:ops",
            source="remoteok",
            title="Junior Data Support Engineer",
            company="OpsCorp",
            url="https://example.com/ops",
            raw_location="Worldwide",
            is_remote_hint=True,
            clean_description="Support hardware datacenter peripheral operations.",
        ),
        RawJobPosting(
            job_id="remotive:senior",
            source="remotive",
            title="Senior Staff AI Director",
            company="BigCorp",
            url="https://example.com/senior",
            raw_location="Worldwide",
            is_remote_hint=True,
            clean_description="Lead global engineering org.",
        ),
    ]

    settings = Settings(
        gemini_api_key="unused-because-mocked",
        discord_webhook_url="https://discord.com/api/webhooks/123/token",
        chroma_db_dir=tmp_path / "chroma_db",
        state_path=tmp_path / "seen_jobs.json",
        resume_skills_cache_path=tmp_path / "resume_skills_cache.json",
    )
    profile = TargetProfile(
        sources=["remotive", "remoteok"],
        pre_filter=PreFilterConfig(
            require_remote_hint=True,
            english_only=True,
            include_keywords=["engineer", "python", "ai", "data"],
            exclude_title_keywords=["senior", "staff", "director"],
        ),
        eligibility=EligibilityConfig(
            require_remote=True,
            allow_visa_sponsored_non_remote=True,
            allowed_experience_levels=["intern", "junior", "unknown"],
            excluded_location_patterns=["us only"],
        ),
        matching=MatchingConfig(
            semantic_weight=0.65,
            skill_overlap_weight=0.35,
            min_semantic_score=0.50,
            min_hybrid_score=0.55,
            top_n_alerts=5,
        ),
    )
    resume = "CS graduate building Python FastAPI AI RAG pipelines with Docker and ChromaDB."

    with httpx.Client(transport=httpx.MockTransport(discord_handler)) as discord_client:
        # Run 1: extracts 2 jobs, alerts ONLY on Python/AI (ops dropped by hybrid score!)
        run1 = run_pipeline(
            settings=settings,
            profile=profile,
            resume_text=resume,
            raw_jobs_override=raw_jobs,
            extractor=FakeExtractor(),
            embedder=_DeterministicEmbedder(),
            skill_extractor=FakeSkillExtractor(),
            gap_analyzer=FakeGapAnalyzer(),
            discord_client=discord_client,
        )

        assert run1.fetched_unique == 3
        assert run1.prefilter_kept == 2
        assert run1.extracted_count == 2
        assert run1.matched_count == 1
        assert run1.alerted_count == 1
        assert extract_calls == 2
        assert skill_calls == 1
        assert gap_calls == 1
        assert len(discord_payloads) == 1
        assert "Junior AI Python Engineer" in discord_payloads[0]["embeds"][0]["title"]

        # Run 2 (next day, same jobs): 0 extractions, 0 skill calls (cached!), 0 duplicate Discord alerts!
        run2 = run_pipeline(
            settings=settings,
            profile=profile,
            resume_text=resume,
            raw_jobs_override=raw_jobs,
            extractor=FakeExtractor(),
            embedder=_DeterministicEmbedder(),
            skill_extractor=FakeSkillExtractor(),
            gap_analyzer=FakeGapAnalyzer(),
            discord_client=discord_client,
        )

        assert run2.skipped_seen == 2
        assert run2.extracted_count == 0
        assert run2.matched_count == 0
        assert run2.alerted_count == 0
        assert extract_calls == 2  # unchanged!
        assert skill_calls == 1    # cache hit!
        assert gap_calls == 1      # unchanged!
        assert len(discord_payloads) == 1  # zero spam!
