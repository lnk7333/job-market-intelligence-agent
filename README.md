# Autonomous Job-Market Intelligence Agent

An automated, 100% free-tier AI agent that scouts remote and international tech internship & junior job postings daily, structures raw HTML descriptions using **Google Gemini + Pydantic v2**, indexes them into a local **ChromaDB** vector store with **asymmetric Gemini embeddings**, ranks opportunities against your resume via **two-stage hybrid scoring**, analyzes missing skill gaps, and pushes color-coded **Discord Webhook** alert cards via **GitHub Actions**.

---

## Architecture

```mermaid
flowchart TD
    A["Public Job APIs (Remotive, RemoteOK, Arbeitnow)"] --> B["HTML Cleaning & Pre-LLM Filter (src/ingestion/fetcher.py)"]
    B --> C{"Seen-Jobs Ledger (src/state.py)"}
    C -- "Already Seen" --> D["Skip (Save Gemini Quota)"]
    C -- "Unseen Candidates" --> E["Structured Extraction via Gemini + Pydantic (src/extraction/parser.py)"]
    E --> F["Gemini Embeddings: RETRIEVAL_DOCUMENT (src/rag/embedder.py)"]
    F --> G[("ChromaDB Persistent Store (data/chroma_db)")]
    H["Resume (data/resume.md or RESUME_CONTENT)"] --> I["SHA-256 Skill Cache + RETRIEVAL_QUERY"]
    I --> J["Stage 1: ChromaDB Metadata Filter + Cosine Search (src/rag/store.py)"]
    G --> J
    J --> K["Stage 2: Hybrid Scoring — Semantic + Skill Overlap (src/rag/matcher.py)"]
    K --> L["Stage 3: Gemini Gap Analysis (src/alerts/gap_analyzer.py)"]
    L --> M["Top-N Color-Coded Discord Cards (src/alerts/discord.py)"]
    M --> N["Persist Ledger (local / orphan GitHub state branch)"]
```

## Key Engineering Highlights

- **Quota-Protecting Pre-Filter:** Strips messy HTML/mojibake and drops ~90%+ obvious mismatches (non-remote, non-English postings, senior/director titles, and non-engineering roles) using word-boundary regex *before* spending a single LLM token.
- **Anti-Hallucination Pydantic Split:** `ExtractedJobMetadata` enforces strict JSON output from Gemini while keeping API-authoritative fields (`job_id`, `url`, `title`, `company`) outside the LLM schema so links and IDs can never be altered.
- **Asymmetric Gemini Embeddings:** Uses `gemini-embedding-001` (`768d`, L2-normalized) with `RETRIEVAL_DOCUMENT` for indexed jobs and `RETRIEVAL_QUERY` for candidate resumes — passed explicitly to ChromaDB to avoid local ONNX downloads and serialization conflicts.
- **Two-Stage Hybrid Scoring:** Combines dense semantic cosine similarity (`65%`) with alias-normalized `tech_stack` overlap (`35%`) against a SHA-256-cached resume skill list — filtering out vague non-coding roles that score decently on prose alone.
- **Zero-Spam Stateless CI Persistence:** Daily GitHub Actions runs warm ChromaDB via `actions/cache` while persisting `seen_jobs.json` on an **orphan `state` branch**, keeping `main` commit history clean and preventing duplicate LLM calls or alerts even if cache evicts.
- **Privacy by Design:** Personal resumes (`data/resume.md`), `.env`, and runtime state are git-ignored; CI reads your resume from the `RESUME_CONTENT` repository secret, while `data/resume.example.md` enables safe `--demo` runs.

---

## Quickstart (Local)

### 1. Clone & Set Up Python 3.11+ Environment
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and add your free [Google AI Studio API key](https://aistudio.google.com/apikey):
```bash
cp .env.example .env
```
- `GEMINI_API_KEY` — required for extraction, embeddings, and gap analysis.
- `DISCORD_WEBHOOK_URL` — optional for `--dry-run`; required for live Discord cards.

### 3. Run the Demo (Safe Dry Run — Zero Discord Spam)
```bash
# Test live API fetching & pre-filtering (0 Gemini calls)
python -m src.main --fetch-only --limit 10

# Run full pipeline against the committed sample resume & print Discord card previews
python -m src.main --demo --dry-run --limit 10
```

### 4. Run With Your Own Resume
Create `data/resume.md` (git-ignored) with your Markdown/plain-text resume, tune `config/profile.yaml` to match your target roles and location preferences, and run:
```bash
python -m src.main --dry-run --limit 15
# When happy with the preview, remove --dry-run to send live Discord cards:
python -m src.main --limit 25
```

---

## Running Tests

The entire test suite runs **100% offline** with mocked HTTP transports, LLM clients, and deterministic embeddings:
```bash
pytest
```

---

## Daily Automation via GitHub Actions

`.github/workflows/daily_scan.yml` runs automatically every day at `01:00 UTC` (and supports manual triggers via **Actions → Daily Job-Market Intelligence Scan → Run workflow**).

Add these **Repository Secrets** under *Settings → Secrets and variables → Actions*:
| Secret | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Gemini extraction, embeddings, and skill-gap analysis |
| `DISCORD_WEBHOOK_URL` | Yes (live) | Target Discord channel webhook for color-coded embed cards |
| `RESUME_CONTENT` | Recommended | Your Markdown resume text (keeps PII completely out of Git) |

On its first run, the workflow automatically creates an isolated orphan `state` branch to persist `seen_jobs.json` without cluttering `main`.

---

## Project Structure

```text
├── .github/workflows/
│   └── daily_scan.yml        # Daily cron + Actions cache + orphan state branch
├── config/
│   └── profile.yaml          # Editable target roles, filters, eligibility & scoring weights
├── data/
│   ├── resume.example.md     # Committed demo resume for --demo mode
│   ├── resume.md             # (git-ignored) Your real resume
│   ├── chroma_db/            # (git-ignored) Local persistent ChromaDB vector store
│   └── seen_jobs.json        # (git-ignored on main) Seen & alerted job ID ledger
├── src/
│   ├── config.py             # pydantic-settings env & YAML profile loader
│   ├── models.py             # Strict Pydantic v2 contracts
│   ├── state.py              # Atomic JSON ledger with 90-day auto-pruning
│   ├── ingestion/fetcher.py  # Remotive, RemoteOK & Arbeitnow API clients + pre-filter
│   ├── extraction/parser.py  # Gemini structured output extractor with retries
│   ├── rag/
│   │   ├── embedder.py       # Asymmetric Gemini embedder (768d L2-normalized)
│   │   ├── store.py          # ChromaDB indexing & metadata-filtered cosine search
│   │   └── matcher.py        # SHA-256 skill cache + two-stage hybrid scorer
│   ├── alerts/
│   │   ├── gap_analyzer.py   # Structured Gemini skill-gap & coaching tip generator
│   │   └── discord.py        # Color-coded Discord Webhook embed formatter & sender
│   └── main.py               # End-to-end CLI & injectable pipeline entrypoint
└── tests/                    # Offline pytest unit & end-to-end integration tests
```

## Roadmap
- [x] **Milestone 1:** Live public job APIs, pre-LLM filtering, Gemini + Pydantic extraction, asymmetric Gemini embeddings & ChromaDB retrieval.
- [x] **Milestone 2:** Seen-jobs deduplication ledger, two-stage hybrid scoring, Gemini skill-gap analysis, color-coded Discord cards, and GitHub Actions automation.
- [ ] **Milestone 3 (Next):** Interactive read-only portfolio Web Dashboard (Streamlit / FastAPI) allowing visitors to paste a resume, toggle search profile filters, and explore pre-indexed matches live in the browser without entering an API key.
