"""Unit tests for the SeenJobsLedger state persistence and pruning logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.models import RawJobPosting
from src.state import JobStateRecord, SeenJobsLedger


def _raw(job_id: str) -> RawJobPosting:
    return RawJobPosting(
        job_id=job_id,
        source="remotive",
        title="Junior Dev",
        company="Acme",
        url=f"https://example.com/{job_id}",
        clean_description="Remote junior developer role.",
    )


def test_ledger_load_missing_file_starts_empty(tmp_path: Path) -> None:
    ledger = SeenJobsLedger.load(tmp_path / "does_not_exist.json")
    assert len(ledger) == 0
    assert not ledger.is_seen("remotive:1")


def test_ledger_save_reload_tracks_seen_and_alerted_separately(tmp_path: Path) -> None:
    state_file = tmp_path / "seen_jobs.json"
    ledger = SeenJobsLedger()
    ledger.mark_seen("remotive:1", source="remotive", url="https://example.com/1")
    ledger.mark_alerted("remotive:2", source="remotive", url="https://example.com/2")
    ledger.save(state_file)

    reloaded = SeenJobsLedger.load(state_file)
    assert len(reloaded) == 2
    assert reloaded.is_seen("remotive:1") is True
    assert reloaded.is_alerted("remotive:1") is False
    assert reloaded.is_seen("remotive:2") is True
    assert reloaded.is_alerted("remotive:2") is True


def test_filter_unseen_skips_already_extracted_jobs() -> None:
    ledger = SeenJobsLedger()
    ledger.mark_seen("remotive:1")

    unseen, skipped = ledger.filter_unseen([_raw("remotive:1"), _raw("remotive:2"), _raw("remotive:3")])
    assert skipped == 1
    assert [j.job_id for j in unseen] == ["remotive:2", "remotive:3"]


def test_prune_older_than_removes_stale_records_only() -> None:
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=120)).isoformat()
    recent_ts = (now - timedelta(days=10)).isoformat()

    ledger = SeenJobsLedger(
        records={
            "remotive:old": JobStateRecord(job_id="remotive:old", first_seen=old_ts, last_seen=old_ts),
            "remotive:fresh": JobStateRecord(job_id="remotive:fresh", first_seen=recent_ts, last_seen=recent_ts),
        }
    )

    removed = ledger.prune_older_than(days=90, now=now)
    assert removed == 1
    assert not ledger.is_seen("remotive:old")
    assert ledger.is_seen("remotive:fresh")
