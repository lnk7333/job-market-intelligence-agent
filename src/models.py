"""Core Pydantic v2 data models shared across ingestion, extraction, RAG, and alerts."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

ExperienceLevel = Literal["intern", "junior", "mid", "senior", "unknown"]


def _normalize_tech_stack(values: list[str]) -> list[str]:
    """Strip whitespace, remove empties, and deduplicate case-insensitively."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        label = item.strip()
        if not label:
            continue
        key = label.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(label)
    return cleaned


class RawJobPosting(BaseModel):
    """Normalized pre-LLM job record returned by API fetchers (authoritative source fields)."""

    job_id: str = Field(min_length=1, description="Namespaced ID, e.g. 'remotive:2069746'")
    source: str = Field(min_length=1, description="Source board name, e.g. 'remotive'")
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    url: str = Field(min_length=1)
    raw_location: str = ""
    is_remote_hint: bool = False
    tags: list[str] = Field(default_factory=list)
    published_at: Optional[str] = None
    clean_description: str = Field(min_length=1, description="HTML-stripped plain-text job description")


class ExtractedJobMetadata(BaseModel):
    """Strict structured output schema enforced on Gemini during job extraction.

    Authoritative fields (job_id, title, company, url) are intentionally excluded so the
    LLM cannot accidentally alter or hallucinate them.
    """

    is_remote: bool = Field(description="True if the role allows remote work, False otherwise")
    experience_level: ExperienceLevel = Field(
        description="One of: intern, junior, mid, senior, unknown"
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Normalized list of programming languages, frameworks, databases, and tools",
    )
    visa_sponsorship: Optional[bool] = Field(
        default=None,
        description="True if explicitly offered, False if explicitly denied, null if unmentioned",
    )
    location_restrictions: Optional[str] = Field(
        default=None,
        description="Geographic or timezone restriction if stated (e.g. 'USA only', 'EU timezones', 'Worldwide')",
    )
    summary: str = Field(
        min_length=1,
        description="Concise 2-sentence plain-text summary of the role and core responsibilities",
    )

    @field_validator("tech_stack")
    @classmethod
    def clean_tech_stack(cls, value: list[str]) -> list[str]:
        return _normalize_tech_stack(value)

    @field_validator("location_restrictions")
    @classmethod
    def clean_location_restrictions(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class JobPosting(BaseModel):
    """Unified, validated job posting stored in ChromaDB and ranked against a resume."""

    job_id: str = Field(min_length=1)
    source: str = Field(default="unknown", min_length=1)
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    url: str = Field(min_length=1)
    is_remote: bool
    experience_level: ExperienceLevel = Field(
        description="One of: intern, junior, mid, senior, unknown"
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Normalized list of tools, languages, frameworks",
    )
    visa_sponsorship: Optional[bool] = None
    location_restrictions: Optional[str] = None
    summary: str = Field(min_length=1, description="2-sentence plain-text summary of the role")

    @field_validator("tech_stack")
    @classmethod
    def clean_tech_stack(cls, value: list[str]) -> list[str]:
        return _normalize_tech_stack(value)

    @field_validator("location_restrictions")
    @classmethod
    def clean_location_restrictions(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @classmethod
    def from_raw_and_extracted(
        cls,
        raw: RawJobPosting,
        extracted: ExtractedJobMetadata,
    ) -> "JobPosting":
        """Combine API-authoritative fields with LLM-extracted metadata into one JobPosting."""
        return cls(
            job_id=raw.job_id,
            source=raw.source,
            title=raw.title,
            company=raw.company,
            url=raw.url,
            is_remote=extracted.is_remote,
            experience_level=extracted.experience_level,
            tech_stack=extracted.tech_stack,
            visa_sponsorship=extracted.visa_sponsorship,
            location_restrictions=extracted.location_restrictions,
            summary=extracted.summary,
        )


class GapAnalysisResult(BaseModel):
    """Structured LLM comparison between a matched job and the user's resume (Milestone 2)."""

    fit_score: int = Field(ge=0, le=100, description="Overall candidate fit score from 0 to 100")
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    fit_rationale: str = Field(min_length=1, description="Concise 1-2 sentence explanation of the match")
    actionable_tip: str = Field(min_length=1, description="One concrete next step to strengthen the application")


class ScoredJobMatch(BaseModel):
    """Final ranked match carrying both heuristic scores and optional LLM gap analysis."""

    job: JobPosting
    semantic_score: float = Field(ge=0.0, le=1.0)
    skill_overlap_score: float = Field(ge=0.0, le=1.0)
    hybrid_score: float = Field(ge=0.0, le=1.0)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills_heuristic: list[str] = Field(default_factory=list)
    gap_analysis: Optional[GapAnalysisResult] = None
