"""Two-stage hybrid job scorer combining semantic vector similarity with tech-stack overlap."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import MatchingConfig
from src.models import JobPosting, ScoredJobMatch

logger = logging.getLogger(__name__)

# Canonical alias map so common variations match reliably (e.g., "Postgres" == "PostgreSQL")
SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "python 3": "python",
    "postgres": "postgresql",
    "psql": "postgresql",
    "node": "nodejs",
    "node.js": "nodejs",
    "next": "nextjs",
    "next.js": "nextjs",
    "react.js": "react",
    "reactjs": "react",
    "vue": "vuejs",
    "vue.js": "vuejs",
    "k8s": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "amazon web services": "aws",
    "rest": "rest apis",
    "rest api": "rest apis",
    "restful apis": "rest apis",
    "restful api": "rest apis",
    "chroma": "chromadb",
    "github action": "github actions",
    "gh actions": "github actions",
    "ci/cd": "cicd",
    "tailwind": "tailwindcss",
    "tailwind css": "tailwindcss",
    "html5": "html",
    "css3": "css",
    "golang": "go",
    "c#": "csharp",
    "c++": "cpp",
    "llms": "llm",
    "large language models": "llm",
    "gemini": "google gemini api",
    "gemini api": "google gemini api",
}


class ExtractedResumeSkills(BaseModel):
    """Pydantic schema used when asking Gemini to extract skills from a resume."""

    skills: list[str] = Field(
        default_factory=list,
        description="Normalized list of concrete technical skills, languages, frameworks, databases, and tools present in the resume.",
    )


class ResumeSkillExtractorProtocol(Protocol):
    """Interface for extracting technical skills from resume text (real Gemini or test mock)."""

    def extract_skills(self, resume_text: str) -> list[str]:
        ...


def normalize_skill(skill: str) -> str:
    """Normalize a single technology label into a canonical comparison key."""
    cleaned = re.sub(r"\s+", " ", skill.strip().lower())
    cleaned = cleaned.strip(".,;:/()[]{}")
    if cleaned in SKILL_ALIASES:
        return SKILL_ALIASES[cleaned]
    # Also normalize dotless JS framework variants like "express.js" -> "expressjs"
    if cleaned.endswith(".js") and len(cleaned) > 3:
        candidate = cleaned.replace(".js", "js")
        return SKILL_ALIASES.get(candidate, candidate)
    return cleaned


def _skill_mentioned_in_text(skill_label: str, normalized_skill: str, resume_lower: str) -> bool:
    """Check if a concrete skill (or its canonical alias) appears cleanly in raw resume text."""
    candidates = {skill_label.strip().lower(), normalized_skill}
    for alias, canon in SKILL_ALIASES.items():
        if canon == normalized_skill:
            candidates.add(alias)

    for term in candidates:
        if not term:
            continue
        escaped = re.escape(term)
        prefix = r"\b" if term[0].isalnum() else ""
        suffix = r"\b" if term[-1].isalnum() else ""
        if re.search(rf"{prefix}{escaped}{suffix}", resume_lower):
            return True
    return False


def compute_skill_overlap(
    job_tech_stack: list[str],
    resume_skills: list[str],
    resume_text: str = "",
) -> tuple[float, list[str], list[str]]:
    """Compare a job's required tech_stack against resume skills + raw resume text.

    Returns:
        `(overlap_ratio, matched_skills, missing_skills)`
        If `job_tech_stack` is empty (e.g., non-coding ops/support roles), overlap is `0.0`
        so vague descriptions do not falsely outrank real technical matches.
    """
    if not job_tech_stack:
        return 0.0, [], []

    normalized_resume_set = {normalize_skill(s) for s in resume_skills if s.strip()}
    resume_lower = resume_text.lower()

    matched: list[str] = []
    missing: list[str] = []

    for raw_skill in job_tech_stack:
        norm = normalize_skill(raw_skill)
        if not norm:
            continue
        if norm in normalized_resume_set or (
            resume_lower and _skill_mentioned_in_text(raw_skill, norm, resume_lower)
        ):
            matched.append(raw_skill)
        else:
            missing.append(raw_skill)

    total = len(matched) + len(missing)
    if total == 0:
        return 0.0, [], []
    return round(len(matched) / total, 4), matched, missing


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in {429, 500, 502, 503, 504}
    return False


class GeminiResumeSkillExtractor:
    """Extracts a clean technical skill list from a resume via Gemini structured output."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        client: Optional[genai.Client] = None,
    ) -> None:
        if not api_key and client is None:
            raise ValueError("GEMINI_API_KEY is required for GeminiResumeSkillExtractor.")
        self.model = model
        self._client = client or genai.Client(api_key=api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        retry=retry_if_exception(_is_retryable_gemini_error),
    )
    def extract_skills(self, resume_text: str) -> list[str]:
        prompt = (
            "Extract every concrete technical skill (programming languages, frameworks, "
            "libraries, databases, cloud platforms, DevOps tools, and AI/ML tools) mentioned "
            "in this resume. Exclude soft skills.\n\n"
            f"Resume:\n{resume_text[:12_000]}"
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ExtractedResumeSkills,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, ExtractedResumeSkills):
            return parsed.skills
        text = getattr(response, "text", None) or "{}"
        return ExtractedResumeSkills.model_validate_json(text).skills


def extract_or_load_resume_skills(
    resume_text: str,
    cache_path: Path,
    extractor: Optional[ResumeSkillExtractorProtocol] = None,
) -> tuple[list[str], bool]:
    """Return `(skills, cache_hit)` using a SHA-256 hash cache to avoid redundant LLM calls."""
    digest = hashlib.sha256(resume_text.strip().encode("utf-8")).hexdigest()
    cache_path = Path(cache_path)

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("resume_sha256") == digest:
                skills = cached.get("skills")
                if isinstance(skills, list):
                    return [str(s) for s in skills], True
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring corrupt resume skill cache '%s': %s", cache_path, exc)

    if extractor is None:
        return [], False

    skills = extractor.extract_skills(resume_text)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_text(
        json.dumps({"resume_sha256": digest, "skills": skills}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, cache_path)
    return skills, False


def rank_hybrid_matches(
    semantic_candidates: list[tuple[JobPosting, float]],
    resume_text: str,
    resume_skills: list[str],
    config: MatchingConfig,
    already_alerted_ids: Optional[set[str]] = None,
    apply_thresholds: bool = True,
) -> list[ScoredJobMatch]:
    """Compute weighted hybrid scores (`semantic + skill_overlap`) and rank Top-N matches."""
    skip_ids = already_alerted_ids or set()
    ranked: list[ScoredJobMatch] = []

    for job, semantic_score in semantic_candidates:
        if job.job_id in skip_ids:
            continue
        if apply_thresholds and semantic_score < config.min_semantic_score:
            continue

        overlap_score, matched, missing = compute_skill_overlap(
            job_tech_stack=job.tech_stack,
            resume_skills=resume_skills,
            resume_text=resume_text,
        )
        hybrid_score = round(
            (config.semantic_weight * semantic_score)
            + (config.skill_overlap_weight * overlap_score),
            4,
        )
        if apply_thresholds and hybrid_score < config.min_hybrid_score:
            continue

        ranked.append(
            ScoredJobMatch(
                job=job,
                semantic_score=round(semantic_score, 4),
                skill_overlap_score=overlap_score,
                hybrid_score=hybrid_score,
                matched_skills=matched,
                missing_skills_heuristic=missing,
            )
        )

    ranked.sort(key=lambda m: (m.hybrid_score, m.semantic_score), reverse=True)
    return ranked[: config.top_n_alerts]
