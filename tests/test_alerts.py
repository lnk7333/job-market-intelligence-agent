"""Offline unit tests for Gemini gap analysis enrichment and Discord embed alerting."""

from __future__ import annotations

import json
import httpx

from src.alerts.discord import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    build_discord_embed,
    pick_embed_color,
    send_discord_alerts,
)
from src.alerts.gap_analyzer import enrich_matches_with_gap_analysis
from src.models import GapAnalysisResult, JobPosting, ScoredJobMatch


def _sample_match(job_id: str = "remotive:1", hybrid_score: float = 0.84) -> ScoredJobMatch:
    job = JobPosting(
        job_id=job_id,
        source="remotive",
        title="Junior AI Backend Engineer",
        company="Acme AI",
        url=f"https://example.com/{job_id}",
        is_remote=True,
        experience_level="junior",
        tech_stack=["Python", "FastAPI", "Docker", "Kubernetes"],
        visa_sponsorship=True,
        location_restrictions="Worldwide",
        summary="Build Python FastAPI AI APIs for remote global users.",
    )
    return ScoredJobMatch(
        job=job,
        semantic_score=0.82,
        skill_overlap_score=0.75,
        hybrid_score=hybrid_score,
        matched_skills=["Python", "FastAPI", "Docker"],
        missing_skills_heuristic=["Kubernetes"],
    )


def test_enrich_matches_with_gap_analysis_handles_partial_failure() -> None:
    class FakeAnalyzer:
        def analyze(self, job: JobPosting, resume_text: str) -> GapAnalysisResult:
            if job.job_id == "remotive:fail":
                raise RuntimeError("Simulated LLM outage")
            return GapAnalysisResult(
                fit_score=86,
                matching_skills=["Python", "FastAPI", "Docker"],
                missing_skills=["Kubernetes"],
                fit_rationale="Strong match on Python backend and container skills.",
                actionable_tip="Highlight your Dockerized FastAPI project in your cover note.",
            )

    matches = [_sample_match("remotive:ok"), _sample_match("remotive:fail")]
    enriched = enrich_matches_with_gap_analysis(matches, "Python resume", FakeAnalyzer())

    assert len(enriched) == 2
    assert enriched[0].gap_analysis is not None
    assert enriched[0].gap_analysis.fit_score == 86
    assert enriched[1].gap_analysis is None


def test_pick_embed_color_and_build_discord_embed_structure() -> None:
    assert pick_embed_color(0.85) == COLOR_GREEN
    assert pick_embed_color(0.72) == COLOR_AMBER
    assert pick_embed_color(0.58) == COLOR_BLUE

    match = _sample_match(hybrid_score=0.84).model_copy(
        update={
            "gap_analysis": GapAnalysisResult(
                fit_score=88,
                matching_skills=["Python", "FastAPI", "Docker"],
                missing_skills=["Kubernetes"],
                fit_rationale="Great backend alignment.",
                actionable_tip="Brush up on Kubernetes pods & deployments.",
            )
        }
    )

    embed = build_discord_embed(match)
    assert embed["color"] == COLOR_GREEN
    assert embed["title"] == "[84% Match] Junior AI Backend Engineer @ Acme AI"
    assert embed["url"] == "https://example.com/remotive:1"
    assert len(embed["title"]) <= 256
    field_map = {f["name"]: f["value"] for f in embed["fields"]}
    assert list(field_map.keys()) == ["Quick Look", "Matched Skills", "Missing Skills", "Tip"]
    assert "Skills matched: 3 of 4" in field_map["Quick Look"]
    assert "Remote" in field_map["Quick Look"]
    assert "Junior" in field_map["Quick Look"]
    assert "Visa Sponsored" in field_map["Quick Look"]
    assert "Hybrid" not in field_map["Quick Look"]
    assert "• Kubernetes" in field_map["Missing Skills"]
    assert embed["footer"]["text"] == "Via remotive"


def test_build_discord_embed_hides_unknown_level_and_unspecified_visa() -> None:
    match = _sample_match(hybrid_score=0.55)
    match = match.model_copy(
        update={
            "job": match.job.model_copy(
                update={"experience_level": "unknown", "visa_sponsorship": None}
            )
        }
    )
    embed = build_discord_embed(match)
    quick_look = embed["fields"][0]["value"]
    assert "unknown" not in quick_look.lower()
    assert "unspecified" not in quick_look.lower()
    assert "Remote" in quick_look


def test_send_discord_alerts_is_silent_on_empty_or_dry_run() -> None:
    called = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called += 1
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert send_discord_alerts([], "https://discord.com/api/webhooks/1/abc", client=client) == []
        assert (
            send_discord_alerts(
                [_sample_match()],
                "https://discord.com/api/webhooks/1/abc",
                dry_run=True,
                client=client,
            )
            == []
        )
    assert called == 0


def test_send_discord_alerts_posts_embeds_and_returns_sent_ids() -> None:
    received_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(204)

    matches = [_sample_match("remotive:1", 0.85), _sample_match("remotive:2", 0.70)]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        sent = send_discord_alerts(
            matches,
            webhook_url="https://discord.com/api/webhooks/1/abc",
            dry_run=False,
            delay_seconds=0.0,
            client=client,
        )

    assert sent == ["remotive:1", "remotive:2"]
    assert len(received_payloads) == 2
    assert received_payloads[0]["embeds"][0]["color"] == COLOR_GREEN
    assert received_payloads[1]["embeds"][0]["color"] == COLOR_AMBER
