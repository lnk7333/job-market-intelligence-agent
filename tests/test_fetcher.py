"""Offline unit tests for job API ingestion, HTML cleaning, deduplication, and pre-filtering."""

from __future__ import annotations

import json
import httpx

from src.config import PreFilterConfig
from src.ingestion.fetcher import (
    ARBEITNOW_URL,
    REMOTEOK_URL,
    REMOTIVE_URL,
    clean_html_description,
    deduplicate_raw_jobs,
    fetch_all_sources,
    prefilter_jobs_with_stats,
)
from src.models import RawJobPosting


def test_clean_html_description_strips_tags_and_repairs_mojibake() -> None:
    raw = (
        "<p>Syneos HealthÂ® is hiring a <b>Junior Python Dev</b>!</p>"
        "<script>alert('ignore me')</script>"
        "<ul><li>Build&nbsp;REST APIs</li><li>Remote â€“ Worldwide</li></ul>"
    )
    cleaned = clean_html_description(raw)
    assert "alert" not in cleaned
    assert "<p>" not in cleaned
    assert "Syneos Health® is hiring a" in cleaned
    assert "Junior Python Dev" in cleaned
    assert "Build REST APIs" in cleaned
    assert "Remote - Worldwide" in cleaned


def test_fetch_all_sources_parses_three_apis_and_skips_remoteok_legal_header() -> None:
    remotive_payload = {
        "jobs": [
            {
                "id": 2069746,
                "url": "https://remotive.com/remote-jobs/software-dev/junior-python-2069746",
                "title": "Junior Python Backend Developer",
                "company_name": "Acme Cloud",
                "category": "Software Development",
                "tags": ["python", "fastapi"],
                "publication_date": "2026-12-15T10:00:00",
                "candidate_required_location": "Worldwide",
                "description": "<p>Build APIs with Python &amp; FastAPI.</p>",
            }
        ]
    }
    remoteok_payload = [
        {"last_updated": 1797490808, "legal": "By using Remote OK API you agree..."},
        {
            "id": "1139087",
            "position": "AI Engineering Intern",
            "company": "VectorLabs",
            "url": "https://remoteok.com/remote-jobs/ai-intern-1139087",
            "location": "Worldwide",
            "tags": ["ai", "python"],
            "date": "2026-12-17T07:00:08+00:00",
            "description": "<p>Work on LLM pipelinesÂ®</p>",
        },
    ]
    arbeitnow_payload = {
        "data": [
            {
                "slug": "junior-data-engineer-berlin-123",
                "title": "Junior Data Engineer",
                "company_name": "EuroData GmbH",
                "url": "https://www.arbeitnow.com/jobs/junior-data-engineer-berlin-123",
                "remote": True,
                "location": "Berlin",
                "tags": ["Data", "Python"],
                "job_types": ["Full time"],
                "created_at": 1797577277,
                "description": "<p>Build ETL pipelines in Python and SQL.</p>",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(REMOTIVE_URL):
            return httpx.Response(200, json=remotive_payload)
        if url.startswith(REMOTEOK_URL):
            return httpx.Response(200, json=remoteok_payload)
        if url.startswith(ARBEITNOW_URL):
            return httpx.Response(200, json=arbeitnow_payload)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_all_sources(["remotive", "remoteok", "arbeitnow"], per_source_limit=10, client=client)

    assert len(jobs) == 3
    ids = {j.job_id for j in jobs}
    assert ids == {
        "remotive:2069746",
        "remoteok:1139087",
        "arbeitnow:junior-data-engineer-berlin-123",
    }
    remoteok_job = next(j for j in jobs if j.source == "remoteok")
    assert remoteok_job.title == "AI Engineering Intern"
    assert "LLM pipelines®" in remoteok_job.clean_description


def test_fetch_all_sources_continues_when_one_board_fails() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(REMOTIVE_URL):
            return httpx.Response(500, text="Upstream error")
        if str(request.url).startswith(ARBEITNOW_URL):
            return httpx.Response(
                200,
                content=json.dumps(
                    {
                        "data": [
                            {
                                "slug": "backend-intern-1",
                                "title": "Backend Intern",
                                "company_name": "SurviveCo",
                                "url": "https://www.arbeitnow.com/jobs/backend-intern-1",
                                "remote": True,
                                "location": "Remote",
                                "tags": ["backend"],
                                "description": "<p>Great internship.</p>",
                            }
                        ]
                    }
                ),
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = fetch_all_sources(["remotive", "arbeitnow"], per_source_limit=5, client=client)

    assert len(jobs) == 1
    assert jobs[0].job_id == "arbeitnow:backend-intern-1"


def test_deduplicate_raw_jobs_drops_duplicate_urls_and_ids() -> None:
    j1 = RawJobPosting(
        job_id="remotive:1",
        source="remotive",
        title="Junior Dev",
        company="Co",
        url="https://example.com/jobs/1/?utm_source=remotive",
        clean_description="Build software.",
    )
    j2 = RawJobPosting(
        job_id="remoteok:99",
        source="remoteok",
        title="Junior Dev",
        company="Co",
        url="https://example.com/jobs/1",
        clean_description="Duplicate URL from another feed.",
    )
    deduped = deduplicate_raw_jobs([j1, j2, j1])
    assert len(deduped) == 1
    assert deduped[0].job_id == "remotive:1"


def test_prefilter_enforces_remote_english_seniority_and_word_boundaries() -> None:
    config = PreFilterConfig(
        require_remote_hint=True,
        english_only=True,
        include_keywords=["software", "python", "ai", "ml", "intern", "junior"],
        exclude_title_keywords=["senior", "sr.", "lead", "vp"],
    )

    jobs = [
        # 1. Should KEEP
        RawJobPosting(
            job_id="remotive:keep",
            source="remotive",
            title="Junior AI Software Engineer",
            company="GoodCo",
            url="https://example.com/1",
            is_remote_hint=True,
            tags=["python"],
            clean_description="Join our remote team building Python AI services.",
        ),
        # 2. Drop: non-remote
        RawJobPosting(
            job_id="arbeitnow:onsite",
            source="arbeitnow",
            title="Junior Python Engineer",
            company="OfficeCo",
            url="https://example.com/2",
            raw_location="Munich",
            is_remote_hint=False,
            clean_description="On-site role in Munich.",
        ),
        # 3. Drop: German ad
        RawJobPosting(
            job_id="arbeitnow:german",
            source="arbeitnow",
            title="Junior Software Developer (m/w/d)",
            company="DeutschGmbH",
            url="https://example.com/3",
            is_remote_hint=True,
            clean_description="Wir suchen dich für spannende Aufgaben mit Python und Docker.",
        ),
        # 4. Drop: excluded senior title
        RawJobPosting(
            job_id="remoteok:senior",
            source="remoteok",
            title="Sr. Python Backend Engineer",
            company="BigCo",
            url="https://example.com/4",
            is_remote_hint=True,
            clean_description="10+ years of experience required.",
        ),
        # 5. Drop: 'ai' must NOT falsely match 'Email' and 'ml' must NOT match 'HTML'
        RawJobPosting(
            job_id="remoteok:falsepos",
            source="remoteok",
            title="Email Marketing & HTML Specialist",
            company="AdsCo",
            url="https://example.com/5",
            is_remote_hint=True,
            tags=["marketing", "html"],
            clean_description="Send email campaigns using HTML templates.",
        ),
        # 6. Drop: non-tech title must NOT sneak in via noisy board tags
        RawJobPosting(
            job_id="remotive:noisytags",
            source="remotive",
            title="Remote Office Assistant",
            company="AgencyCo",
            url="https://example.com/6",
            is_remote_hint=True,
            tags=["frontend", "python", "ai"],
            clean_description="Handle administrative bookkeeping and scheduling.",
        ),
    ]

    kept, stats = prefilter_jobs_with_stats(jobs, config)

    assert [j.job_id for j in kept] == ["remotive:keep"]
    assert stats.total_input == 6
    assert stats.dropped_non_remote == 1
    assert stats.dropped_non_english == 1
    assert stats.dropped_excluded_title == 1
    assert stats.dropped_missing_tech_keyword == 2
    assert stats.kept == 1
