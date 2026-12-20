"""Structured job metadata extraction using Google Gemini and Pydantic v2 schemas."""

from __future__ import annotations

import logging
import time
from typing import Optional, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.models import ExtractedJobMetadata, JobPosting, RawJobPosting

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are a precise technical recruiting data extractor.
Given a raw job posting, extract structured metadata matching the required JSON schema.

Rules:
- is_remote: True if the role permits remote work (fully remote or remote-first); False if strictly on-site or hybrid requiring regular office attendance.
- experience_level: Choose strictly one of "intern", "junior", "mid", "senior", or "unknown".
  - "intern": internship, student, co-op, working student.
  - "junior": entry-level, new grad, associate, 0-2 years of experience.
  - "mid": 3-5 years of experience, standard Engineer II / mid-level roles.
  - "senior": 5+ years of experience, Senior, Staff, Principal, Lead, Architect.
  - "unknown": genuinely unclear from the posting.
- tech_stack: List only concrete technical skills (programming languages, frameworks, libraries, databases, cloud platforms, DevOps tools). Exclude soft skills like "communication" or "teamwork". Use standard clean names (e.g., "Python", "PostgreSQL", "Docker", "AWS").
- visa_sponsorship: True if visa sponsorship or relocation support is explicitly offered; False if the posting explicitly says no sponsorship / local work authorization required; null if not mentioned.
- location_restrictions: Concise geographic or timezone requirement if stated (e.g., "USA only", "EU timezones", "Worldwide"), otherwise null.
- summary: Exactly 2 concise plain-text sentences summarizing what the role builds and its primary technical focus.
"""


class JobExtractorProtocol(Protocol):
    """Interface implemented by GeminiJobExtractor and offline test doubles."""

    def extract_metadata(self, raw: RawJobPosting) -> ExtractedJobMetadata:
        """Extract structured metadata from a single RawJobPosting."""
        ...


def build_extraction_prompt(raw: RawJobPosting, max_description_chars: int = 12_000) -> str:
    """Format a RawJobPosting into a compact, deterministic prompt for Gemini."""
    description = raw.clean_description
    if len(description) > max_description_chars:
        description = description[:max_description_chars] + "\n...[truncated]"

    tags_str = ", ".join(raw.tags) if raw.tags else "None"
    location_str = raw.raw_location or "Not specified"

    return (
        f"Job Title: {raw.title}\n"
        f"Company: {raw.company}\n"
        f"Source Board: {raw.source}\n"
        f"Location Hint: {location_str}\n"
        f"Remote Hint from Board: {raw.is_remote_hint}\n"
        f"Board Tags: {tags_str}\n\n"
        f"Job Description:\n{description}"
    )


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Retry only on rate limits (429), transient server errors (5xx), or network timeouts."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code in {429, 500, 502, 503, 504}
    return False


class GeminiJobExtractor:
    """Extracts validated ExtractedJobMetadata using Gemini structured JSON outputs."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        max_description_chars: int = 12_000,
        request_delay_seconds: float = 0.0,
        client: Optional[genai.Client] = None,
    ) -> None:
        if not api_key and client is None:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiJobExtractor. "
                "Add it to your .env file or pass a configured genai.Client."
            )
        self.model = model
        self.max_description_chars = max_description_chars
        self.request_delay_seconds = request_delay_seconds
        self._client = client or genai.Client(api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        retry=retry_if_exception(_is_retryable_gemini_error),
    )
    def _generate_raw(self, prompt: str) -> object:
        """Invoke Gemini with native Pydantic structured output enforcement."""
        return self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=ExtractedJobMetadata,
            ),
        )

    def extract_metadata(self, raw: RawJobPosting) -> ExtractedJobMetadata:
        """Extract and validate structured metadata for a single raw job posting."""
        prompt = build_extraction_prompt(raw, max_description_chars=self.max_description_chars)
        response = self._generate_raw(prompt)

        if self.request_delay_seconds > 0:
            time.sleep(self.request_delay_seconds)

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, ExtractedJobMetadata):
            return parsed

        text = getattr(response, "text", None)
        if not text:
            raise ValueError(f"Empty response from Gemini for job {raw.job_id}")

        return ExtractedJobMetadata.model_validate_json(text)


def extract_job_postings(
    raw_jobs: list[RawJobPosting],
    extractor: JobExtractorProtocol,
) -> tuple[list[JobPosting], int]:
    """Extract structured JobPosting objects for a batch, safely skipping failed items.

    Returns:
        `(extracted_jobs, failed_count)`
    """
    extracted_jobs: list[JobPosting] = []
    failed_count = 0

    for raw in raw_jobs:
        try:
            metadata = extractor.extract_metadata(raw)
            posting = JobPosting.from_raw_and_extracted(raw, metadata)
            extracted_jobs.append(posting)
        except (ValidationError, ValueError) as exc:
            failed_count += 1
            logger.warning("Malformed extraction output for %s (%s): %s", raw.job_id, raw.title, exc)
        except Exception as exc:
            failed_count += 1
            logger.warning("Extraction failed for %s (%s): %s", raw.job_id, raw.title, exc)

    return extracted_jobs, failed_count
