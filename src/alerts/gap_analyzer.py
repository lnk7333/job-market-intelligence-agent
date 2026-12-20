"""Structured Gemini skill-gap analysis comparing top job matches against a resume."""

from __future__ import annotations

import logging
from typing import Optional, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.models import GapAnalysisResult, JobPosting, ScoredJobMatch

logger = logging.getLogger(__name__)

GAP_SYSTEM_INSTRUCTION = """You are a friendly, concise technical career coach talking directly to the candidate ("you").
Compare the candidate's resume against a matched job posting and output structured JSON:
- fit_score: Integer 0-100 representing realistic overall fit.
- matching_skills: Concrete tools, languages, or concepts from the job that you already have (max 6 concise items).
- missing_skills: Concrete technical skills requested by the job that are missing or weak on your resume (max 5 concise items; empty list if none).
- fit_rationale: 1 short sentence addressed directly to "you" explaining why this role fits (never say "the candidate").
- actionable_tip: 1 short, punchy sentence addressed directly to "you" with one concrete next step before applying (never say "the candidate").
"""


class GapAnalyzerProtocol(Protocol):
    """Interface implemented by GeminiGapAnalyzer and offline test mocks."""

    def analyze(self, job: JobPosting, resume_text: str) -> GapAnalysisResult:
        ...


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in {429, 500, 502, 503, 504}
    return False


def build_gap_prompt(job: JobPosting, resume_text: str) -> str:
    """Format a compact comparison prompt for Gemini gap analysis."""
    stack = ", ".join(job.tech_stack) if job.tech_stack else "Not explicitly listed"
    location = job.location_restrictions or ("Remote" if job.is_remote else "On-site")
    return (
        f"=== TARGET JOB ===\n"
        f"Title: {job.title}\n"
        f"Company: {job.company}\n"
        f"Experience Level: {job.experience_level}\n"
        f"Remote/Location: {'Remote' if job.is_remote else 'On-site'} ({location})\n"
        f"Required Tech Stack: {stack}\n"
        f"Summary: {job.summary}\n\n"
        f"=== CANDIDATE RESUME ===\n"
        f"{resume_text[:10_000]}"
    )


class GeminiGapAnalyzer:
    """Runs structured skill-gap analysis using Gemini JSON schema outputs."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        client: Optional[genai.Client] = None,
    ) -> None:
        if not api_key and client is None:
            raise ValueError("GEMINI_API_KEY is required for GeminiGapAnalyzer.")
        self.model = model
        self._client = client or genai.Client(api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        retry=retry_if_exception(_is_retryable_gemini_error),
    )
    def analyze(self, job: JobPosting, resume_text: str) -> GapAnalysisResult:
        prompt = build_gap_prompt(job, resume_text)
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=GAP_SYSTEM_INSTRUCTION,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=GapAnalysisResult,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, GapAnalysisResult):
            return parsed
        text = getattr(response, "text", None)
        if not text:
            raise ValueError(f"Empty gap analysis response from Gemini for {job.job_id}")
        return GapAnalysisResult.model_validate_json(text)


def enrich_matches_with_gap_analysis(
    matches: list[ScoredJobMatch],
    resume_text: str,
    analyzer: GapAnalyzerProtocol,
) -> list[ScoredJobMatch]:
    """Attach Gemini GapAnalysisResult to each Top-N match, tolerating per-item failures."""
    enriched: list[ScoredJobMatch] = []
    for match in matches:
        try:
            gap = analyzer.analyze(match.job, resume_text)
            enriched.append(match.model_copy(update={"gap_analysis": gap}))
        except Exception as exc:
            logger.warning(
                "Gap analysis failed for %s (%s); keeping heuristic skills: %s",
                match.job.job_id,
                match.job.title,
                exc,
            )
            enriched.append(match)
    return enriched
