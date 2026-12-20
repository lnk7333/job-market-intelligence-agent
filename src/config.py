"""Application settings, YAML target profile loader, and resume resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PreFilterConfig(BaseModel):
    """Fast rule-based filters applied before calling Gemini."""

    require_remote_hint: bool = True
    english_only: bool = True
    include_keywords: list[str] = Field(default_factory=list)
    exclude_title_keywords: list[str] = Field(default_factory=list)


class EligibilityConfig(BaseModel):
    """Hard metadata filters applied after structured LLM extraction."""

    require_remote: bool = True
    allow_visa_sponsored_non_remote: bool = True
    allowed_experience_levels: list[str] = Field(
        default_factory=lambda: ["intern", "junior", "unknown"]
    )
    excluded_location_patterns: list[str] = Field(default_factory=list)


class MatchingConfig(BaseModel):
    """Weights and thresholds for hybrid search and Discord alerting."""

    semantic_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    skill_overlap_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    min_semantic_score: float = Field(default=0.50, ge=0.0, le=1.0)
    min_hybrid_score: float = Field(default=0.55, ge=0.0, le=1.0)
    top_n_alerts: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def validate_weights(self) -> "MatchingConfig":
        total = self.semantic_weight + self.skill_overlap_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"semantic_weight + skill_overlap_weight must equal 1.0 (got {total:.2f})"
            )
        return self


class TargetProfile(BaseModel):
    """Full job-search targeting configuration loaded from config/profile.yaml."""

    sources: list[str] = Field(default_factory=lambda: ["remotive", "remoteok", "arbeitnow"])
    pre_filter: PreFilterConfig = Field(default_factory=PreFilterConfig)
    eligibility: EligibilityConfig = Field(default_factory=EligibilityConfig)
    matching: MatchingConfig = Field(default_factory=MatchingConfig)


class Settings(BaseSettings):
    """Environment-backed runtime settings (reads from `.env` and OS env vars)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: Optional[str] = None
    discord_webhook_url: Optional[str] = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)

    chroma_db_dir: Path = Path("data/chroma_db")
    resume_path: Path = Path("data/resume.md")
    example_resume_path: Path = Path("data/resume.example.md")
    resume_content: Optional[str] = None
    profile_path: Path = Path("config/profile.yaml")
    state_path: Path = Path("data/seen_jobs.json")
    resume_skills_cache_path: Path = Path("data/resume_skills_cache.json")


def load_profile(path: Path) -> TargetProfile:
    """Load and validate the YAML target profile."""
    if not path.exists():
        raise FileNotFoundError(f"Target profile not found at: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return TargetProfile.model_validate(raw)


def load_resume_text(settings: Settings, demo: bool = False) -> tuple[str, str]:
    """Resolve the resume text and return `(content, source_description)`.

    Priority:
    1. If `demo=True`, use `data/resume.example.md`.
    2. If `RESUME_CONTENT` env var is set (e.g., GitHub Actions secret), use it.
    3. Otherwise read `settings.resume_path` (`data/resume.md`).
    """
    if demo:
        if not settings.example_resume_path.exists():
            raise FileNotFoundError(
                f"Example resume not found at: {settings.example_resume_path}"
            )
        return (
            settings.example_resume_path.read_text(encoding="utf-8").strip(),
            f"demo ({settings.example_resume_path})",
        )

    if settings.resume_content and settings.resume_content.strip():
        return settings.resume_content.strip(), "env (RESUME_CONTENT)"

    if settings.resume_path.exists():
        return (
            settings.resume_path.read_text(encoding="utf-8").strip(),
            f"file ({settings.resume_path})",
        )

    raise FileNotFoundError(
        f"Resume not found at '{settings.resume_path}' and RESUME_CONTENT is not set. "
        "Create data/resume.md with your resume, or pass --demo to test with data/resume.example.md."
    )
