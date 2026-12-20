"""End-to-end CLI & pipeline orchestrator for the Autonomous Job-Market Intelligence Agent."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Optional

import httpx

from src.alerts.discord import format_match_for_console, send_discord_alerts
from src.alerts.gap_analyzer import (
    GapAnalyzerProtocol,
    GeminiGapAnalyzer,
    enrich_matches_with_gap_analysis,
)
from src.config import Settings, TargetProfile, load_profile, load_resume_text
from src.extraction.parser import (
    GeminiJobExtractor,
    JobExtractorProtocol,
    extract_job_postings,
)
from src.ingestion.fetcher import fetch_all_sources, prefilter_jobs_with_stats
from src.models import RawJobPosting, ScoredJobMatch
from src.rag.embedder import EmbedderProtocol, GeminiEmbedder
from src.rag.matcher import (
    GeminiResumeSkillExtractor,
    ResumeSkillExtractorProtocol,
    extract_or_load_resume_skills,
    rank_hybrid_matches,
)
from src.rag.store import JobVectorStore
from src.state import SeenJobsLedger

logger = logging.getLogger(__name__)


@dataclass
class PipelineSummary:
    """Structured metrics returned by `run_pipeline` for CLI reporting and tests."""

    fetched_unique: int = 0
    prefilter_kept: int = 0
    skipped_seen: int = 0
    extracted_count: int = 0
    failed_extractions: int = 0
    upserted_count: int = 0
    total_indexed: int = 0
    eligible_semantic_count: int = 0
    matched_count: int = 0
    alerted_count: int = 0
    matches: list[ScoredJobMatch] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.matches is None:
            self.matches = []


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep httpx/httpcore quiet so secret webhook URLs never appear in terminal or CI logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-intel-agent",
        description="Autonomous Job-Market Intelligence Agent: ingest, extract, hybrid-match, analyze gaps, and alert Discord.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Fetch and pre-filter live jobs only (0 Gemini calls).",
    )
    parser.add_argument(
        "--milestone1",
        action="store_true",
        help="Alias for a dry-run semantic/hybrid preview without Discord delivery.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use the committed sample resume (data/resume.example.md) instead of data/resume.md.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full pipeline and print Discord card previews without sending webhooks.",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help="Comma-separated override of job boards (e.g. remotive,remoteok,arbeitnow).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum unseen pre-filtered jobs to extract with Gemini per run (default: 25).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override maximum number of alerts/matches returned (default: config/profile.yaml).",
    )
    parser.add_argument(
        "--recheck-existing",
        action="store_true",
        help="Include previously alerted jobs when matching (useful after editing your resume).",
    )
    parser.add_argument(
        "--no-gap-analysis",
        action="store_true",
        help="Skip Gemini gap analysis and rely solely on hybrid semantic + skill-overlap scoring.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def run_pipeline(
    settings: Settings,
    profile: TargetProfile,
    resume_text: str,
    *,
    sources: Optional[list[str]] = None,
    limit: int = 25,
    top_k: Optional[int] = None,
    dry_run: bool = False,
    recheck_existing: bool = False,
    enable_gap_analysis: bool = True,
    # Injectable dependencies for clean offline integration tests & future GUIs
    raw_jobs_override: Optional[list[RawJobPosting]] = None,
    extractor: Optional[JobExtractorProtocol] = None,
    embedder: Optional[EmbedderProtocol] = None,
    skill_extractor: Optional[ResumeSkillExtractorProtocol] = None,
    gap_analyzer: Optional[GapAnalyzerProtocol] = None,
    discord_client: Optional[httpx.Client] = None,
) -> PipelineSummary:
    """Execute the full end-to-end Job-Market Intelligence Agent pipeline."""
    summary = PipelineSummary()
    active_sources = sources or profile.sources
    matching_cfg = profile.matching.model_copy(
        update={"top_n_alerts": top_k} if top_k is not None else {}
    )

    # [1/6] Load persistent seen/alerted ledger & prune stale entries (>90 days)
    ledger = SeenJobsLedger.load(settings.state_path)
    pruned = ledger.prune_older_than(days=90)
    if pruned:
        logger.info("Pruned %d stale entries (>90d) from %s", pruned, settings.state_path)

    # [2/6] Fetch, pre-filter, and skip already-seen jobs
    raw_jobs = (
        raw_jobs_override
        if raw_jobs_override is not None
        else fetch_all_sources(active_sources, per_source_limit=100)
    )
    kept, stats = prefilter_jobs_with_stats(raw_jobs, profile.pre_filter)
    unseen_jobs, skipped_seen = ledger.filter_unseen(kept)
    candidates = unseen_jobs[: max(0, limit)]

    summary.fetched_unique = stats.total_input
    summary.prefilter_kept = stats.kept
    summary.skipped_seen = skipped_seen

    print(
        f"[1/6] Ingestion: {stats.total_input} fetched -> {stats.kept} pre-filtered "
        f"(dropped: {stats.dropped_non_remote} non-remote, {stats.dropped_non_english} non-English, "
        f"{stats.dropped_excluded_title} senior, {stats.dropped_missing_tech_keyword} non-tech)"
    )
    print(
        f"[2/6] Memory Ledger: {skipped_seen} already seen (skipped) -> "
        f"{len(candidates)} new jobs queued for Gemini (limit={limit})"
    )

    # Validate API key only if live Gemini components are needed
    needs_live_gemini = any(
        dep is None for dep in (extractor, embedder, skill_extractor, gap_analyzer)
    )
    api_key = settings.gemini_api_key or ""
    if needs_live_gemini and (not api_key or api_key == "your_gemini_api_key_here"):
        raise ValueError(
            "GEMINI_API_KEY is not set in .env. "
            "Copy .env.example to .env and add your free key from Google AI Studio."
        )

    # [3/6] Extract structured metadata for NEW unseen jobs via Gemini + Pydantic
    job_extractor = extractor or GeminiJobExtractor(api_key=api_key, model=settings.gemini_model)
    if candidates:
        print(f"[3/6] Extracting metadata for {len(candidates)} new jobs via {settings.gemini_model}...")
        extracted_jobs, failed = extract_job_postings(candidates, job_extractor)
        for job in extracted_jobs:
            ledger.mark_seen(job.job_id, source=job.source, url=job.url)
        summary.extracted_count = len(extracted_jobs)
        summary.failed_extractions = failed
        print(f"      Extracted {len(extracted_jobs)} validated JobPostings (failed: {failed})")
    else:
        extracted_jobs = []
        print("[3/6] Extraction: 0 new jobs to extract (Gemini quota saved!)")

    # [4/6] Embed & upsert new jobs into persistent ChromaDB
    vec_embedder = embedder or GeminiEmbedder(
        api_key=api_key,
        model=settings.gemini_embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    store = JobVectorStore(persist_dir=settings.chroma_db_dir, embedder=vec_embedder)
    upserted = store.upsert_jobs(extracted_jobs)
    summary.upserted_count = upserted
    summary.total_indexed = store.count()
    print(f"[4/6] Vector Store: upserted {upserted} jobs (total indexed in ChromaDB: {summary.total_indexed})")

    # [5/6] Two-Stage Hybrid Search (ChromaDB metadata filter + semantic + skill overlap)
    resume_skill_ext = skill_extractor or GeminiResumeSkillExtractor(
        api_key=api_key, model=settings.gemini_model
    )
    resume_skills, cache_hit = extract_or_load_resume_skills(
        resume_text=resume_text,
        cache_path=settings.resume_skills_cache_path,
        extractor=resume_skill_ext,
    )
    print(
        f"[5/6] Hybrid Matching: loaded {len(resume_skills)} resume skills "
        f"({'cache hit' if cache_hit else 'fresh Gemini extraction'})"
    )

    semantic_candidates = store.query_jobs(
        resume_text=resume_text,
        eligibility=profile.eligibility,
        n_results=max(matching_cfg.top_n_alerts * 4, 20),
        min_semantic_score=0.0,
    )
    summary.eligible_semantic_count = len(semantic_candidates)

    already_alerted = (
        set()
        if recheck_existing
        else {job.job_id for job, _ in semantic_candidates if ledger.is_alerted(job.job_id)}
    )

    matches = rank_hybrid_matches(
        semantic_candidates=semantic_candidates,
        resume_text=resume_text,
        resume_skills=resume_skills,
        config=matching_cfg,
        already_alerted_ids=already_alerted,
        apply_thresholds=True,
    )
    summary.matched_count = len(matches)
    print(
        f"      Eligible in ChromaDB: {len(semantic_candidates)} -> "
        f"above hybrid threshold ({matching_cfg.min_hybrid_score:.0%}): {len(matches)}"
    )

    # [6/6] Gap Analysis & Discord Alerting
    if matches and enable_gap_analysis:
        print(f"[6/6] Running Gemini gap analysis on Top {len(matches)} matches...")
        analyzer = gap_analyzer or GeminiGapAnalyzer(api_key=api_key, model=settings.gemini_model)
        matches = enrich_matches_with_gap_analysis(matches, resume_text, analyzer)
    elif matches:
        print(f"[6/6] Skipping Gemini gap analysis (--no-gap-analysis); preparing {len(matches)} alerts...")
    else:
        print("[6/6] Alerts: 0 new matches above threshold — staying silent on Discord.")
        # Helpful diagnostic preview during dry-run when eligible jobs fell below hybrid cutoff
        if dry_run and semantic_candidates:
            diagnostic = rank_hybrid_matches(
                semantic_candidates=semantic_candidates,
                resume_text=resume_text,
                resume_skills=resume_skills,
                config=matching_cfg,
                already_alerted_ids=already_alerted,
                apply_thresholds=False,
            )
            if diagnostic:
                top = diagnostic[0]
                print(
                    f"      (Diagnostic: highest eligible job was '{top.job.title} @ {top.job.company}' "
                    f"at {top.hybrid_score:.1%} hybrid = {top.semantic_score:.1%} semantic / "
                    f"{top.skill_overlap_score:.1%} skills — below {matching_cfg.min_hybrid_score:.0%} cutoff)"
                )

    summary.matches = matches
    if matches:
        print(f"\n=== Match Cards ({'DRY RUN PREVIEW' if dry_run else 'LIVE ALERTS'}) ===")
        for idx, match in enumerate(matches, 1):
            print("\n" + format_match_for_console(match, rank=idx))

    sent_ids = send_discord_alerts(
        matches=matches,
        webhook_url=settings.discord_webhook_url,
        dry_run=dry_run,
        client=discord_client,
    )
    for match in matches:
        if match.job.job_id in sent_ids:
            ledger.mark_alerted(match.job.job_id, source=match.job.source, url=match.job.url)
    summary.alerted_count = len(sent_ids)

    # Persist ledger so newly seen (and newly alerted) jobs are remembered on the next run
    ledger.save(settings.state_path)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    settings = Settings()
    profile = load_profile(settings.profile_path)
    sources = (
        [s.strip() for s in args.sources.split(",") if s.strip()]
        if args.sources
        else profile.sources
    )

    if args.fetch_only:
        raw_jobs = fetch_all_sources(sources, per_source_limit=100)
        kept, stats = prefilter_jobs_with_stats(raw_jobs, profile.pre_filter)
        print(
            f"Fetched {stats.total_input} unique jobs -> kept {stats.kept} "
            f"(dropped: {stats.dropped_non_remote} non-remote, {stats.dropped_non_english} non-English, "
            f"{stats.dropped_excluded_title} senior, {stats.dropped_missing_tech_keyword} non-tech)"
        )
        for idx, job in enumerate(kept[: args.limit], 1):
            print(f"  {idx}. [{job.source}] {job.title} @ {job.company} ({job.raw_location or 'Unspecified'})")
        return 0

    try:
        resume_text, resume_source = load_resume_text(settings, demo=args.demo)
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    dry_run = bool(args.dry_run or args.milestone1)
    print(f"Starting Autonomous Job-Market Intelligence Agent (resume: {resume_source}, dry_run={dry_run})")

    try:
        summary = run_pipeline(
            settings=settings,
            profile=profile,
            resume_text=resume_text,
            sources=sources,
            limit=args.limit,
            top_k=args.top_k,
            dry_run=dry_run,
            recheck_existing=args.recheck_existing,
            enable_gap_analysis=not args.no_gap_analysis,
        )
    except ValueError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"\nDone! Extracted: {summary.extracted_count} | Indexed: {summary.total_indexed} "
        f"| Matches: {summary.matched_count} | Discord Alerts Sent: {summary.alerted_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
