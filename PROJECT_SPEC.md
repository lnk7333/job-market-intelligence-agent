# Project: Autonomous Job-Market Intelligence Agent

## 1. Objective
Build an automated, production-ready AI agent that ingests remote and international tech internship/junior job postings, extracts structured metadata using an LLM, stores them in a local vector database (RAG), matches them against a user's resume using hybrid search, identifies missing skill gaps, and sends high-signal alerts to Discord.

## 2. Core Architecture & Pipeline
1. **Ingestion (`src/ingestion/`):** Fetch live tech job postings from free, structured public APIs (starting with **Remotive**, **RemoteOK**, and **Arbeitnow** to avoid scraping blocks). Deduplicate by job ID/URL.
2. **Structured Extraction (`src/extraction/`):** Clean raw HTML descriptions and pass them to a free-tier LLM (Gemini 2.5 Flash or Groq Llama 3) with strict **Pydantic** structured output enforcement.
3. **RAG & Hybrid Search (`src/rag/`):**
   - Index extracted job descriptions and metadata into a local **ChromaDB** persistent vector store.
   - Embed the user's resume (`data/resume.txt` or `.md`).
   - Run hybrid search: apply hard metadata filters first (e.g., `is_remote == True`, `experience_level in ["intern", "junior"]`), then rank by semantic similarity against the resume.
4. **Gap Analysis & Alerting (`src/alerts/`):** For matches above a configurable similarity threshold (e.g., `0.75`), run an LLM comparison between the job's required `tech_stack` and the user's resume to output a concise bulleted list of missing skills. Push formatted embed cards to a **Discord Webhook**.
5. **Automation (`.github/workflows/`):** Schedule daily runs via a GitHub Actions cron job.

## 3. Target Tech Stack (100% Free Tier)
- **Language:** Python 3.11+
- **Environment:** `venv` or `uv`, `python-dotenv` for secrets
- **HTTP / Parsing:** `httpx` (or `requests`), `beautifulsoup4`
- **LLM & Validation:** `pydantic` v2, `google-genai` (or `groq` / `openai`-compatible SDK)
- **Vector DB:** `chromadb` (local persistent storage)
- **Testing:** `pytest`

## 4. Core Pydantic Schema (`src/models.py`)
```python
from pydantic import BaseModel, Field
from typing import List, Optional

class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str
    url: str
    is_remote: bool
    experience_level: str = Field(description="One of: intern, junior, mid, senior, unknown")
    tech_stack: List[str] = Field(default_factory=list, description="Normalized list of tools, languages, frameworks")
    visa_sponsorship: Optional[bool] = None
    location_restrictions: Optional[str] = None
    summary: str = Field(description="2-sentence plain-text summary of the role")
```

## 5. Proposed Folder Structure

```text
job-intel-agent/
├── .github/workflows/
│   └── daily_scan.yml
├── data/
│   ├── chroma_db/          # Git-ignored local vector store
│   └── resume.md           # User resume for matching
├── src/
│   ├── __init__.py
│   ├── config.py           # Env vars & settings
│   ├── models.py           # Pydantic schemas
│   ├── ingestion/
│   │   └── fetcher.py      # Remotive / RemoteOK / Arbeitnow API clients
│   ├── extraction/
│   │   └── parser.py       # HTML cleaner + LLM structured extraction
│   ├── rag/
│   │   └── store.py        # ChromaDB indexing & hybrid search
│   ├── alerts/
│   │   └── discord.py      # Gap analysis + Discord webhook sender
│   └── main.py             # End-to-end pipeline entrypoint
├── tests/
│   └── test_models.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Milestone 1 (Start Here — Vertical Slice)

Do not build the entire system at once. Implement and verify these steps first:

1. Initialize the folder structure, `.gitignore`, `.env.example`, and `requirements.txt`.
2. Implement `src/models.py` with the `JobPosting` schema.
3. Build `src/ingestion/fetcher.py` to fetch 10–20 live software/AI/data jobs from the Remotive or Arbeitnow API and strip HTML tags.
4. Build `src/extraction/parser.py` to convert raw job postings into validated `JobPosting` objects using the LLM API.
5. Build `src/rag/store.py` to upsert the extracted jobs into a local ChromaDB collection and run a test query against a sample resume string.

## 7. Engineering Constraints

* Never hardcode API keys; load everything via `.env`.
* Include basic error handling/retries for API rate limits and malformed LLM responses.
* Keep functions modular and type-hinted so unit tests (`pytest`) can be added easily.
