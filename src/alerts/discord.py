"""Color-coded Discord Webhook embed formatting and delivery."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.models import ScoredJobMatch

logger = logging.getLogger(__name__)

# Color-coded embed sidebar tiers
COLOR_GREEN = 0x2ECC71  # >= 80% hybrid match (Strong Match)
COLOR_AMBER = 0xF39C12  # 65% - 79% hybrid match (Good Match)
COLOR_BLUE = 0x3498DB   # < 65% hybrid match (Worth Exploring)


class TransientDiscordError(Exception):
    """Raised on retryable Discord webhook HTTP responses (429 / 5xx)."""


def _truncate(text: str, max_len: int) -> str:
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def pick_embed_color(hybrid_score: float) -> int:
    """Select the Discord embed accent color based on hybrid match strength."""
    if hybrid_score >= 0.80:
        return COLOR_GREEN
    if hybrid_score >= 0.65:
        return COLOR_AMBER
    return COLOR_BLUE


def _format_bullets(items: list[str], empty_message: str, limit: int = 5) -> str:
    if not items:
        return empty_message
    return "\n".join(f"• {item}" for item in items[:limit])


def _build_quick_look_line(
    match: ScoredJobMatch,
    matched_count: int,
    total_skills: int,
) -> str:
    """Build a single clean badge line omitting empty/unknown values and ML jargon."""
    job = match.job
    badges: list[str] = ["Remote" if job.is_remote else "On-site"]

    if job.experience_level and job.experience_level != "unknown":
        badges.append(job.experience_level.capitalize())

    if job.location_restrictions:
        badges.append(_truncate(job.location_restrictions, 65))

    if job.visa_sponsorship is True:
        badges.append("Visa Sponsored")
    elif job.visa_sponsorship is False:
        badges.append("No Visa")

    if total_skills > 0:
        badges.append(f"Skills matched: {matched_count} of {total_skills}")

    return " · ".join(badges)


def build_discord_embed(match: ScoredJobMatch) -> dict[str, Any]:
    """Build a clean, human-friendly Discord rich embed card for one ScoredJobMatch."""
    job = match.job
    gap = match.gap_analysis
    pct = round(match.hybrid_score * 100)

    matched_skills = gap.matching_skills if (gap and gap.matching_skills) else match.matched_skills
    missing_skills = gap.missing_skills if gap is not None else match.missing_skills_heuristic
    total_skills = len(matched_skills) + len(missing_skills)

    quick_look = _build_quick_look_line(match, len(matched_skills), total_skills)

    fields: list[dict[str, Any]] = [
        {
            "name": "Quick Look",
            "value": _truncate(quick_look, 1024),
            "inline": False,
        },
        {
            "name": "Matched Skills",
            "value": _truncate(
                ", ".join(matched_skills[:6]) if matched_skills else "None directly matched",
                1024,
            ),
            "inline": True,
        },
        {
            "name": "Missing Skills",
            "value": _truncate(
                _format_bullets(missing_skills, "No major gaps detected", limit=5),
                1024,
            ),
            "inline": True,
        },
    ]

    if gap is not None:
        fields.append(
            {
                "name": "Tip",
                "value": _truncate(gap.actionable_tip, 1024),
                "inline": False,
            }
        )

    return {
        "title": _truncate(f"[{pct}% Match] {job.title} @ {job.company}", 256),
        "url": job.url,
        "color": pick_embed_color(match.hybrid_score),
        "description": _truncate(job.summary, 4096),
        "fields": fields,
        "footer": {
            "text": f"Via {job.source}",
        },
    }


def format_match_for_console(match: ScoredJobMatch, rank: int) -> str:
    """Render a clean terminal preview of a match card for `--dry-run` and local logs."""
    job = match.job
    gap = match.gap_analysis
    pct = round(match.hybrid_score * 100)
    tier = "GREEN" if match.hybrid_score >= 0.80 else ("AMBER" if match.hybrid_score >= 0.65 else "BLUE")

    matched = gap.matching_skills if (gap and gap.matching_skills) else match.matched_skills
    missing = gap.missing_skills if gap is not None else match.missing_skills_heuristic
    quick_look = _build_quick_look_line(match, len(matched), len(matched) + len(missing))

    lines = [
        f"  #{rank} [{pct}% Match | {tier}] {job.title} @ {job.company}",
        f"      Quick Look: {quick_look}",
        f"      Matched:    {', '.join(matched[:6]) if matched else 'None'}",
        f"      Missing:    {', '.join(missing[:5]) if missing else 'No major gaps detected'}",
    ]
    if gap is not None:
        lines.append(f"      Tip:        {gap.actionable_tip}")
    lines.append(f"      Apply:      {job.url}")
    return "\n".join(lines)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.RequestError, TransientDiscordError)),
)
def _post_embed(client: httpx.Client, webhook_url: str, embed: dict[str, Any]) -> None:
    response = client.post(webhook_url, json={"embeds": [embed]})
    if response.status_code == 429 or response.status_code >= 500:
        raise TransientDiscordError(f"Discord returned HTTP {response.status_code}")
    response.raise_for_status()


def send_discord_alerts(
    matches: list[ScoredJobMatch],
    webhook_url: Optional[str],
    dry_run: bool = False,
    delay_seconds: float = 0.5,
    client: Optional[httpx.Client] = None,
) -> list[str]:
    """Send Top-N color-coded embed cards to Discord.

    Returns the list of `job_id`s successfully delivered to Discord (empty in dry-run or
    when `matches` is empty — silent on 0-match days).
    """
    if not matches:
        logger.info("No new matches above threshold; staying silent on Discord.")
        return []

    if dry_run:
        logger.info("Dry-run enabled: skipping Discord webhook delivery for %d matches.", len(matches))
        return []

    if not webhook_url or not webhook_url.strip():
        logger.warning("DISCORD_WEBHOOK_URL is not configured; skipping live Discord delivery.")
        return []

    owns_client = client is None
    http_client = client or httpx.Client(timeout=15.0)
    sent_ids: list[str] = []

    try:
        for idx, match in enumerate(matches):
            embed = build_discord_embed(match)
            try:
                _post_embed(http_client, webhook_url.strip(), embed)
                sent_ids.append(match.job.job_id)
                if delay_seconds > 0 and idx < len(matches) - 1:
                    time.sleep(delay_seconds)
            except Exception as exc:
                logger.warning("Failed to send Discord alert for %s: %s", match.job.job_id, exc)
    finally:
        if owns_client:
            http_client.close()

    return sent_ids
