"""Persistent JSON ledger tracking seen and alerted job postings across runs."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from src.models import RawJobPosting

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso(value: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class JobStateRecord(BaseModel):
    """Tracks lifecycle timestamps for a single job posting."""

    job_id: str
    source: str = ""
    url: str = ""
    first_seen: str = Field(default_factory=_utc_now_iso)
    last_seen: str = Field(default_factory=_utc_now_iso)
    alerted_at: Optional[str] = None


class SeenJobsLedger:
    """In-memory + JSON-backed memory of seen and alerted job IDs.

    Prevents:
    1. Re-extracting already-processed jobs with Gemini (protects free API quota).
    2. Sending duplicate Discord alerts across daily GitHub Actions runs.
    """

    def __init__(self, records: Optional[dict[str, JobStateRecord]] = None) -> None:
        self._records: dict[str, JobStateRecord] = records or {}

    def __len__(self) -> int:
        return len(self._records)

    @classmethod
    def load(cls, path: Path) -> "SeenJobsLedger":
        """Load ledger from JSON file, returning an empty ledger on first run."""
        path = Path(path)
        if not path.exists():
            return cls()

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not parse state file '%s' (%s); starting fresh.", path, exc)
            return cls()

        entries = raw.get("jobs", {}) if isinstance(raw, dict) else {}
        records: dict[str, JobStateRecord] = {}
        for job_id, item in entries.items():
            try:
                records[job_id] = JobStateRecord.model_validate(item)
            except Exception as exc:
                logger.warning("Skipping malformed state entry '%s': %s", job_id, exc)
        return cls(records=records)

    def save(self, path: Path) -> None:
        """Atomically persist the ledger as deterministic, git-diff-friendly JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": _utc_now_iso(),
            "jobs": {
                job_id: self._records[job_id].model_dump()
                for job_id in sorted(self._records)
            },
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)

    def is_seen(self, job_id: str) -> bool:
        """Return True if this job was already fetched and extracted in a prior run."""
        return job_id in self._records

    def is_alerted(self, job_id: str) -> bool:
        """Return True if a Discord alert was already sent for this job."""
        rec = self._records.get(job_id)
        return rec is not None and rec.alerted_at is not None

    def mark_seen(self, job_id: str, source: str = "", url: str = "") -> None:
        """Record that a job has been extracted/indexed."""
        now = _utc_now_iso()
        existing = self._records.get(job_id)
        if existing is not None:
            existing.last_seen = now
            if source and not existing.source:
                existing.source = source
            if url and not existing.url:
                existing.url = url
        else:
            self._records[job_id] = JobStateRecord(
                job_id=job_id,
                source=source,
                url=url,
                first_seen=now,
                last_seen=now,
            )

    def mark_alerted(self, job_id: str, source: str = "", url: str = "") -> None:
        """Record that a Discord alert was sent for this job (also marks it seen)."""
        now = _utc_now_iso()
        self.mark_seen(job_id=job_id, source=source, url=url)
        self._records[job_id].alerted_at = now

    def filter_unseen(self, raw_jobs: list[RawJobPosting]) -> tuple[list[RawJobPosting], int]:
        """Split fetched raw jobs into unseen candidates and count of already-seen skips."""
        unseen: list[RawJobPosting] = []
        skipped = 0
        for job in raw_jobs:
            if self.is_seen(job.job_id):
                # Refresh last_seen so active jobs aren't pruned prematurely
                self.mark_seen(job.job_id, source=job.source, url=job.url)
                skipped += 1
            else:
                unseen.append(job)
        return unseen, skipped

    def prune_older_than(self, days: int = 90, now: Optional[datetime] = None) -> int:
        """Remove entries whose `last_seen` is older than `days` to keep state small."""
        cutoff = (now or _utc_now()) - timedelta(days=days)
        stale_ids: list[str] = []
        for job_id, rec in self._records.items():
            seen_dt = _parse_iso(rec.last_seen)
            if seen_dt is not None and seen_dt < cutoff:
                stale_ids.append(job_id)

        for job_id in stale_ids:
            del self._records[job_id]
        return len(stale_ids)
