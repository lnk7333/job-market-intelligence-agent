"""Public job-board API clients, HTML cleaner, deduplicator, and pre-LLM filter."""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import PreFilterConfig
from src.models import RawJobPosting

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": "JobMarketIntelligenceAgent/0.1 (https://github.com/portfolio-job-intel-agent)",
    "Accept": "application/json",
}

REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
REMOTEOK_URL = "https://remoteok.com/api"
ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"

# Common UTF-8-as-Latin1 mojibake sequences observed in public job feeds (e.g., RemoteOK)
_MOJIBAKE_REPLACEMENTS = {
    "Â®": "®",
    "Â©": "©",
    "Â ": " ",
    "Â\xa0": " ",
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€“": "-",
    "â€”": "—",
    "â€¢": "•",
    "â€¦": "...",
}

_GERMAN_TITLE_MARKER = re.compile(r"\((?:m/w/d|w/m/d|d/m/w|m/w/x|w/m/x|m/f/d)\)", re.IGNORECASE)
_GERMAN_STOPWORDS = re.compile(
    r"\b(?:und|für|fuer|mit|wir|suchen|dich|deine|aufgaben|profil|unbefristeter|arbeitsvertrag|stellenangebot|bewerbung|teamfähigkeit)\b",
    re.IGNORECASE,
)


class TransientHTTPError(Exception):
    """Raised on retryable HTTP status codes (429 / 5xx)."""


@dataclass
class FilterStats:
    """Breakdown of how many jobs passed or were filtered out before calling Gemini."""

    total_input: int = 0
    dropped_non_remote: int = 0
    dropped_non_english: int = 0
    dropped_excluded_title: int = 0
    dropped_missing_tech_keyword: int = 0
    kept: int = 0


def clean_html_description(raw_html: Optional[str]) -> str:
    """Strip HTML tags, unescape entities, repair common mojibake, and normalize whitespace."""
    if not raw_html:
        return ""

    text = raw_html
    for bad, good in _MOJIBAKE_REPLACEMENTS.items():
        text = text.replace(bad, good)

    # Unescape before parsing so escaped tags like &lt;p&gt; are also cleaned cleanly
    unescaped = html.unescape(text)
    soup = BeautifulSoup(unescaped, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    plain = soup.get_text(separator="\n")
    plain = html.unescape(plain)
    for bad, good in _MOJIBAKE_REPLACEMENTS.items():
        plain = plain.replace(bad, good)

    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in plain.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def _canonicalize_url(url: str) -> str:
    """Normalize a job URL for reliable cross-source deduplication."""
    parts = urlsplit(url.strip())
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def _epoch_to_iso(value: Any) -> Optional[str]:
    """Convert a Unix timestamp (int/str) to ISO-8601 UTC string when possible."""
    if value is None:
        return None
    try:
        ts = int(value)
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return str(value)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.RequestError, TransientHTTPError)),
)
def _get_json(client: httpx.Client, url: str, params: Optional[dict[str, Any]] = None) -> Any:
    """Perform an HTTP GET returning JSON, with retries on transient network/429/5xx errors."""
    response = client.get(url, params=params)
    if response.status_code == 429 or response.status_code >= 500:
        raise TransientHTTPError(f"Transient HTTP {response.status_code} from {url}")
    response.raise_for_status()
    return response.json()


def fetch_remotive(client: httpx.Client, limit: int = 100) -> list[RawJobPosting]:
    """Fetch remote jobs from the Remotive public API."""
    payload = _get_json(client, REMOTIVE_URL)
    items = payload.get("jobs", []) if isinstance(payload, dict) else []
    results: list[RawJobPosting] = []

    for item in items[:limit]:
        job_id = item.get("id")
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        desc = clean_html_description(item.get("description"))
        if not (job_id and title and url and desc):
            continue

        tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
        category = (item.get("category") or "").strip()
        if category and category.lower() not in {t.lower() for t in tags}:
            tags.append(category)

        results.append(
            RawJobPosting(
                job_id=f"remotive:{job_id}",
                source="remotive",
                title=title,
                company=(item.get("company_name") or "Unknown").strip(),
                url=url,
                raw_location=(item.get("candidate_required_location") or "").strip(),
                is_remote_hint=True,
                tags=tags,
                published_at=item.get("publication_date"),
                clean_description=desc,
            )
        )
    return results


def fetch_remoteok(client: httpx.Client, limit: int = 100) -> list[RawJobPosting]:
    """Fetch remote jobs from the RemoteOK public API (skipping element 0 legal metadata)."""
    payload = _get_json(client, REMOTEOK_URL)
    items = payload if isinstance(payload, list) else []
    results: list[RawJobPosting] = []

    for item in items:
        if len(results) >= limit:
            break
        if not isinstance(item, dict):
            continue
        # RemoteOK element 0 contains {"last_updated": ..., "legal": ...} instead of a job
        if "position" not in item or "id" not in item:
            continue

        job_id = str(item.get("id") or "").strip()
        title = (item.get("position") or "").strip()
        url = (item.get("url") or item.get("apply_url") or "").strip()
        desc = clean_html_description(item.get("description"))
        if not (job_id and title and url and desc):
            continue

        tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
        results.append(
            RawJobPosting(
                job_id=f"remoteok:{job_id}",
                source="remoteok",
                title=title,
                company=(item.get("company") or "Unknown").strip(),
                url=url,
                raw_location=(item.get("location") or "").strip(),
                is_remote_hint=True,
                tags=tags,
                published_at=item.get("date") or _epoch_to_iso(item.get("epoch")),
                clean_description=desc,
            )
        )
    return results


def fetch_arbeitnow(client: httpx.Client, limit: int = 100) -> list[RawJobPosting]:
    """Fetch international/European tech jobs from the Arbeitnow public API."""
    payload = _get_json(client, ARBEITNOW_URL)
    items = payload.get("data", []) if isinstance(payload, dict) else []
    results: list[RawJobPosting] = []

    for item in items[:limit]:
        slug = (item.get("slug") or "").strip()
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        desc = clean_html_description(item.get("description"))
        if not (slug and title and url and desc):
            continue

        tags = [
            str(t).strip()
            for t in (item.get("tags") or []) + (item.get("job_types") or [])
            if str(t).strip()
        ]
        results.append(
            RawJobPosting(
                job_id=f"arbeitnow:{slug}",
                source="arbeitnow",
                title=title,
                company=(item.get("company_name") or "Unknown").strip(),
                url=url,
                raw_location=(item.get("location") or "").strip(),
                is_remote_hint=bool(item.get("remote", False)),
                tags=tags,
                published_at=_epoch_to_iso(item.get("created_at")),
                clean_description=desc,
            )
        )
    return results


SOURCE_FETCHERS: dict[str, Callable[[httpx.Client, int], list[RawJobPosting]]] = {
    "remotive": fetch_remotive,
    "remoteok": fetch_remoteok,
    "arbeitnow": fetch_arbeitnow,
}


def fetch_all_sources(
    sources: list[str],
    per_source_limit: int = 100,
    client: Optional[httpx.Client] = None,
) -> list[RawJobPosting]:
    """Fetch jobs across all configured sources, logging and skipping failed boards."""
    owns_client = client is None
    http_client = client or httpx.Client(
        headers=DEFAULT_HEADERS,
        timeout=20.0,
        follow_redirects=True,
    )
    collected: list[RawJobPosting] = []

    try:
        for source in sources:
            key = source.strip().lower()
            fetcher = SOURCE_FETCHERS.get(key)
            if fetcher is None:
                logger.warning("Unknown job source '%s'; skipping.", source)
                continue
            try:
                jobs = fetcher(http_client, per_source_limit)
                logger.info("Fetched %d raw jobs from %s", len(jobs), key)
                collected.extend(jobs)
            except Exception as exc:
                logger.warning("Failed to fetch from %s: %s", key, exc)
    finally:
        if owns_client:
            http_client.close()

    return deduplicate_raw_jobs(collected)


def deduplicate_raw_jobs(jobs: list[RawJobPosting]) -> list[RawJobPosting]:
    """Remove duplicate job postings by namespaced job_id or canonical URL."""
    unique: list[RawJobPosting] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()

    for job in jobs:
        canon_url = _canonicalize_url(job.url)
        if job.job_id in seen_ids or canon_url in seen_urls:
            continue
        seen_ids.add(job.job_id)
        seen_urls.add(canon_url)
        unique.append(job)
    return unique


def _build_keyword_pattern(keywords: list[str]) -> Optional[re.Pattern[str]]:
    """Compile a case-insensitive word-boundary regex so short terms ('ai', 'ml', 'vp') match cleanly."""
    cleaned = [kw.strip() for kw in keywords if kw.strip()]
    if not cleaned:
        return None
    parts = []
    for kw in cleaned:
        escaped = re.escape(kw)
        # Only add trailing \b when keyword ends in an alphanumeric character (handles 'sr.')
        suffix = r"\b" if kw[-1].isalnum() else ""
        parts.append(rf"\b{escaped}{suffix}")
    return re.compile("|".join(parts), re.IGNORECASE)


def _looks_non_english(job: RawJobPosting) -> bool:
    """Lightweight heuristic to skip non-English (primarily German Arbeitnow) job ads."""
    sample = f"{job.title}\n{job.clean_description[:600]}"
    german_hits = len(_GERMAN_STOPWORDS.findall(sample))
    if _GERMAN_TITLE_MARKER.search(job.title) and german_hits >= 1:
        return True
    return german_hits >= 4


def prefilter_jobs_with_stats(
    jobs: list[RawJobPosting],
    config: PreFilterConfig,
) -> tuple[list[RawJobPosting], FilterStats]:
    """Apply fast rule-based filtering before Gemini extraction and return `(kept, stats)`."""
    stats = FilterStats(total_input=len(jobs))
    include_pattern = _build_keyword_pattern(config.include_keywords)
    exclude_pattern = _build_keyword_pattern(config.exclude_title_keywords)

    kept: list[RawJobPosting] = []
    for job in jobs:
        if config.require_remote_hint and not (
            job.is_remote_hint or "remote" in job.raw_location.lower()
        ):
            stats.dropped_non_remote += 1
            continue

        if config.english_only and _looks_non_english(job):
            stats.dropped_non_english += 1
            continue

        if exclude_pattern and exclude_pattern.search(job.title):
            stats.dropped_excluded_title += 1
            continue

        if include_pattern:
            # Match against job.title only: job boards frequently attach noisy boilerplate
            # tech tags (e.g. 'frontend', 'AI/ML') to non-engineering roles like copywriters.
            if not include_pattern.search(job.title):
                stats.dropped_missing_tech_keyword += 1
                continue

        kept.append(job)

    stats.kept = len(kept)
    return kept, stats


def prefilter_jobs(jobs: list[RawJobPosting], config: PreFilterConfig) -> list[RawJobPosting]:
    """Convenience wrapper returning only the filtered job list."""
    kept, _ = prefilter_jobs_with_stats(jobs, config)
    return kept
