# Nubra Compliance Planner — Project Overview

A retrieval-grounded compliance planning API for Indian securities regulation (SEBI/NSE). Given a business scenario, it produces a **Plan** (compliant steps), **Not Allowed** (prohibited actions with alternatives), and **Open Questions** (unsettled points) — every claim backed by verbatim citations from 16 regulatory documents.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        COMPLIANCE PLANNER SERVICE                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Client ──► POST /v1/plan ──► FastAPI ──► Pipeline                         │
│                    │              │         │                                 │
│                    │              │         ▼                                 │
│                    │              │   ┌─────────┐                             │
│                    │              │   │Understand│──► Actors, activities,     │
│                    │              │   │  Step    │     registrations, queries │
│                    │              │   └────┬────┘                             │
│                    │              │        │                                  │
│                    │              │        ▼                                  │
│                    │              │   ┌─────────┐                             │
│                    │              │   │ Retrieve │──► Hybrid search (BM25 +   │
│                    │              │   │  Step    │     embeddings + RRF)      │
│                    │              │   └────┬────┘     Filters superseded      │
│                    │              │        │                                  │
│                    │              │        ▼                                  │
│                    │              │   ┌─────────┐                             │
│                    │              │   │  Draft   │──► Plan/Not Allowed/Open Q │
│                    │              │   │  Step    │     with citations         │
│                    │              │   └────┬────┘                             │
│                    │              │        │                                  │
│                    │              │        ▼                                  │
│                    │              │   ┌─────────┐                             │
│                    │              │   │ Verify   │──► Quote existence +       │
│                    │              │   │  Step    │     claim support check    │
│                    │              │   └────┬────┘                             │
│                    │              │        │                                  │
│                    │              │        ▼                                  │
│                    │              │   JSON Response                           │
│                    │              │                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────────┐
                    │        LLM GATEWAY                 │
                    │  • Model registry (config/models)  │
                    │  • Rate limiting (RPM + TPM)       │
                    │  • Retries + exponential backoff   │
                    │  • Fallback across providers       │
                    │  • Budget accounting (reserve/settle)│
                    └───────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
              ┌──────────┐    ┌──────────┐    ┌──────────┐
              │  Groq    │    │  Gemini  │    │  Mistral │
              │ gpt-oss  │    │ flash    │    │ small/   │
              │ 20b      │    │ lite     │    │ med/large│
              └──────────┘    └──────────┘    └──────────┘
```

---

## Project Structure

```
nubra_assignment/
├── api/                    # FastAPI service
│   ├── main.py            # App factory, routes, error handlers
│   └── __init__.py
│
├── client/                 # Installable Python client (pip install ./client)
│   ├── pyproject.toml
│   └── src/nubra_client/
│       ├── client.py      # Sync + Async clients
│       ├── models.py      # Pydantic request/response models
│       └── errors.py      # Typed exceptions
│
├── config/                 # All configuration (YAML)
│   ├── models.yaml        # Model registry + routes + fallbacks
│   ├── pipeline.yaml      # Pipeline params (top_k, budgets, tokens)
│   ├── search.yaml        # Embedding model config
│   ├── pipeline.yaml      # Pipeline settings
│   ├── selected.yaml      # Optimizer output (chosen model per step)
│   └── supersession.yaml  # Document authority + replacements
│
├── data/                   # Built artifacts (committed for fresh-start)
│   ├── index/             # Search index (built at Docker build)
│   │   ├── chunks.jsonl       # 5,013 clause-sized chunks
│   │   ├── embeddings.npy     # BGE-small embeddings
│   │   ├── bm25_tokens.json   # Tokenized corpus for BM25
│   │   ├── clean_pages.jsonl  # Cleaned page text
│   │   └── index_manifest.json
│   └── supersession.yaml  # Document authority map
│
├── documents/              # 16 SEBI/NSE source PDFs/DOCX (~640 pages)
│   ├── 01_SEBI_2025-02-04_Retail-Algo-Framework.pdf
│   ├── 02_SEBI_2025-09-30_Glide-Path.pdf
│   ├── ... (16 total)
│
├── eval/                   # Evaluation harness
│   ├── scenarios.jsonl    # 21 test scenarios with expected citations
│   ├── run.py            # Runs eval, writes reports/eval.csv
│   └── scoring.py        # Accuracy, hallucination rate, citation matching
│
├── ingest/                 # Offline document processing
│   ├── extract.py        # PDF/DOCX → page text (OCR fallback for Doc 03, 16)
│   ├── clean.py          # Remove headers/footers, prior-text blocks
│   ├── chunk.py          # Clause-aware chunking + supersession tagging
│   ├── build_index.py    # BM25 + BGE-small embeddings → index artifacts
│   └── search.py         # HybridSearch (BM25 + embeddings + RRF + reranker)
│
├── llm/                    # Core pipeline + gateway
│   ├── pipeline.py       # 4-step pipeline + retrieval + verification
│   ├── gateway.py        # Model registry, rate limits, retries, budget
│   ├── prompts/
│   │   ├── understand.txt  # Scenario → search queries
│   │   ├── draft.txt       # Sources + scenario → Plan/NotAllowed/OpenQ
│   │   └── verify.txt      # Claim + quote → supported?
│   └── gateway.py        # LLMGateway, rate limiters, cost meter
│
├── optimize/               # Model optimizer CLI
│   ├── __main__.py       # `python -m optimize --eval --min-quality 0.8 --budget-usd 5`
│   ├── runner.py         # Budgeted greedy search
│   └── search.py         # Search strategy
│
├── reports/                # Generated outputs (gitignored)
│   ├── eval.csv          # Per-scenario metrics
│   └── optimize.csv      # Optimizer trial results
│
├── tests/
│   ├── unit/             # Pipeline, gateway, search, chunking tests
│   ├── load/             # 25-request staggered load test
│   └── client/           # Client library tests
│
├── writeup/               # 2-page engineering write-up (LaTeX)
│   └── report.tex
│
├── Dockerfile             # Builds image + downloads model + builds index
├── docker-compose.yml     # `docker compose up --build` starts service
├── requirements.txt       # Python deps (incl. python-dotenv)
├── .env.example           # Template for API keys
├── .gitignore
└── README.md
```

---

## Document Corpus (16 Files)

| # | File | Type | Pages | Authority | Status |
|---|------|------|-------|-----------|--------|
| 01 | SEBI Retail Algo Framework (Feb 2025) | PDF | 6 | SEBI Circular | Current |
| 02 | SEBI Glide Path (Sep 2025) | PDF | 3 | SEBI Circular | Current |
| 03 | NSE Implementation Standards (May 2025) | PDF | 6 | NSE Circular | Current* |
| 04 | NSE Covering Circular (Jul 2025) | PDF | 1 | NSE Circular | Current |
| 05 | NSE Annexure I Operational Modalities (Jul 2025) | PDF | 16 | NSE Annexure | Current |
| 06 | NSE Annexure 2 Empanelment Criteria (Jul 2025) | DOCX | - | NSE Annexure | Current |
| 07 | NSE Annexure 9 Client Terms (Jul 2025) | DOCX | - | NSE Annexure | Current |
| 08 | NSE Corrigendum (Sep 2025) | PDF | 4 | NSE Circular | Current |
| 09 | NSE Retail Algo FAQ (Nov 2025) | PDF | 3 | NSE FAQ | Current |
| 10 | NSE Trading Software Circular (Apr 2025) | PDF | 53 | NSE Circular | **Superseded** |
| 11 | NSE Trading Software Circular (Apr 2026) | PDF | 74 | NSE Circular | **Current** |
| 12 | NSE Static IP Undertaking (Nov 2026) | PDF | 3 | NSE Circular | **Current** |
| 13 | SEBI RA Regulations (Nov 2025) | PDF | 38 | SEBI Regulation | **Superseded** |
| 14 | SEBI RA Regulations (Oct 2026) | PDF | 38 | SEBI Regulation | **Current** |
| 15 | SEBI RA Master Circular (Feb 2026) | PDF | 107 | SEBI Circular | Current |
| 16 | SEBI Trading Software & 2FA (Jun 2026) | PDF | 244 | SEBI Circular | **Uncertain** (redline) |

*Doc 03 has OCR gaps (missing clauses C.3, I.h) — OCR fallback used.

**Supersession Map** (from `data/supersession.yaml`):
- Doc 11 replaces Doc 10 (full replacement)
- Doc 14 amends Doc 13 (RA rules, e.g., institutional call recordings)
- Doc 12 overrides Doc 03/09 on static IP eligibility
- Doc 08 revises Doc 05/06 (provisional empanelment, ISO 27001)
- Doc 02 changes start dates from Doc 01/04
- Doc 09 FAQ: circulars prevail over FAQ per FAQ's own disclaimer

---

## Pipeline Flow (4 Steps)

### 1. Understand
- **Input**: Scenario text
- **Output**: `{actors, activities, registrations, search_queries[3-6]}`
- **Model**: Fast/cheap (Groq → Mistral-small → Gemini)
- **Prompt**: `llm/prompts/understand.txt`

### 2. Retrieve
- **Input**: Search queries from Understand
- **Process**: BM25 + BGE-small embeddings → RRF → authority-weighted → top 20
- **Filters**: Only `status != "superseded"` (includes `current`, `amended_in_part`, `uncertain`)
- **Authority weights**: SEBI (1) > NSE Circular/Annexure (2) > NSE FAQ (3)

### 3. Draft
- **Input**: Scenario + numbered sources (S1, S2... with doc, page, text)
- **Output**: Strict JSON: `{plan, not_allowed, open_questions}` with citations
- **Model**: Strongest (Gemini → Groq → Mistral-medium)
- **Prompt**: `llm/prompts/draft.txt` — includes citation rules, supersession rules, scenario-type guidance

### 4. Verify
- **Input**: Draft claims + their citations
- **Process**: 
  1. Code check: quote exists on cited page (fuzzy match, 90% threshold)
  2. Code check: document is current
  3. LLM check: quote → claim support (conservative)
- **Failures**: Move to `open_questions` or drop
- **Model**: Fast/cheap (Groq → Mistral-small → Gemini)

---

## LLM Gateway (`llm/gateway.py`)

Centralizes all model interactions:

| Feature | Implementation |
|---------|----------------|
| **Model Registry** | Loads `config/models.yaml` → validated Pydantic models |
| **Rate Limiting** | Per-model token buckets: RPM + TPM (thread-safe) |
| **Retries** | Exponential backoff + jitter, respects `Retry-After` |
| **Timeouts** | Per-model configurable |
| **Fallback** | On 429/5xx/timeout → next model in route |
| **Budget** | Reserve-then-settle under lock (never overspend) |
| **Providers** | OpenAI-compatible + Anthropic Messages |

**Routes** (from `config/models.yaml`):
```yaml
understand: [groq-gpt-oss-20b, gemini-flash-lite, mistral-small]
draft:      [groq-gpt-oss-20b, gemini-flash-lite, mistral-medium]
verify:     [groq-gpt-oss-20b, gemini-flash-lite, mistral-small]
```

---

## Evaluation (`eval/`)

**21 Scenarios** (`eval/scenarios.jsonl`) covering:
- Plan scenarios (S01, S11, S15, S17, S18, S19, S20)
- Not Allowed (S03, S04, S05, S07, S16)
- Amended/Replaced (S06, S08, S09, S10, S11, S12)
- Unsettled (S13, S14, S21)

**Metrics** (`eval/scoring.py`):
- **Accuracy**: Required points covered with correct citations
- **Coverage**: Points mentioned (regardless of citation)
- **Hallucination Rate**: Claims with invalid/missing citations
- **Cost per Answer**: Actual token usage × configured prices
- **Latency**: p50 / p95 end-to-end

**Run**: `python -m eval.run` → `reports/eval.csv`

---

## Optimizer (`optimize/`)

```bash
python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

**Strategy**: Budgeted greedy search
1. Start with cheapest model on every step
2. Evaluate on 6-scenario screen
3. Upgrade step causing most failures
4. Confirm on full 21 scenarios
5. Hard budget cap enforced via gateway

**Outputs**:
- `config/selected.yaml` — chosen model per step + fallbacks
- `reports/optimize.csv` — every trial (quality, cost, latency)

---

## Deployment (One Command)

```bash
# 1. Clone + configure
git clone <repo>
cd nubra_assignment
cp .env.example .env
# Edit .env with your API keys

# 2. Start (builds index, downloads model, starts API)
docker compose up --build

# 3. Test
curl -X POST localhost:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"scenario": "..."}'

# 4. Run eval/optimizer/tests
docker compose run planner python -m eval.run
docker compose run planner python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run planner pytest
pip install ./client && pytest client/tests
```

**Dockerfile** builds index at build time (no runtime generation), downloads BGE-small embedding model, installs Tesseract OCR + poppler.

---

## Client Library (`client/`)

```bash
pip install ./client
```

```python
from nubra_client import PlannerClient, BudgetExceededError, RateLimitedError

client = PlannerClient(base_url="http://localhost:8000")
try:
    result = client.plan("A fintech wants to place orders via shared API key...")
    for step in result.plan:
        print(f"- {step.step} [{step.citations[0].document}]")
except BudgetExceededError:
    print("Request would exceed budget")
except RateLimitedError:
    print("All models rate limited")
```

Features: sync + async, typed models, typed exceptions, safe retries (only on retryable errors).

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Clause-level chunks** | One rule per chunk → precise citations, smaller prompts |
| **Authority-weighted RRF** | SEBI > NSE > FAQ; newer docs boosted within same authority |
| **Supersession in chunk metadata** | `status: current/amended_in_part/superseded/uncertain` enables filtering |
| **Reserve-then-settle budget** | Never overspend under concurrent load |
| **Fuzzy quote verification** | Catches OCR/spacing differences, rejects invented quotes |
| **Config-only model changes** | `models.yaml` + `selected.yaml` — no code changes for new models |
| **Index at build time** | Fresh copy starts instantly, no runtime generation |
| **Doc 16 included (uncertain)** | Redline doc searchable but flagged, verifier rejects unsupported claims |

---

## Current Status & Known Gaps

| Area | Status |
|------|--------|
| **Pipeline** | ✅ Complete (4 steps, verification, citations) |
| **Retrieval** | ✅ Hybrid search + authority weighting + Doc 16 |
| **Models** | ✅ 5 models configured, fallback chains |
| **Gateway** | ✅ Rate limits, retries, fallbacks, budget |
| **API** | ✅ FastAPI + Pydantic + typed errors |
| **Client** | ✅ Sync/async + typed exceptions |
| **Docker** | ✅ One-command, index at build |
| **Tests** | ✅ Unit + load test (staggered) |
| **Eval** | ⚠️ **Accuracy ~27%** (target 0.80) — needs paid API quota |
| **Optimizer** | ⚠️ No real `optimize.csv`/`selected.yaml` — needs quota |
| **Write-up** | ⚠️ LaTeX ready, needs real numbers from eval |

**Main Blocker**: Free tier API quotas exhausted (Groq 100/day, Gemini 500/day, Mistral requires billing). Paid quota needed to run full 21-scenario eval and optimizer.

---

## Quick Start for Contributors

```bash
# Local dev
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add API keys

# Run API
python -m uvicorn api.main:app --reload

# Run tests
pytest tests/unit -v
pytest tests/load/load_test.py  # Requires running server

# Build Docker
docker compose up --build

# Clean rebuild
docker compose down -v && docker compose up --build
```

---

## Files to Review for Deep Understanding

1. `llm/pipeline.py` — Core pipeline, retrieval, verification
2. `llm/gateway.py` — Model routing, rate limiting, budget
3. `llm/prompts/draft.txt` — Drafting logic + citation rules
4. `ingest/search.py` — Hybrid search implementation
5. `eval/scoring.py` — How accuracy/hallucination measured
6. `config/models.yaml` — Model registry + routes
7. `data/supersession.yaml` — Document authority map
8. `docker-compose.yml` + `Dockerfile` — Deployment

---

*Last updated: December 2026*