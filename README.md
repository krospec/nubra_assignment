# Nubra Compliance Planner

A retrieval-grounded compliance planning API built around the provided SEBI and
exchange circular corpus. It uses cleaned, page-aware passages, hybrid BM25 and
local-embedding retrieval, supersession filtering, and a four-stage
understand/retrieve/draft/verify pipeline.

## Requirements

- Python 3.11 or newer
- Tesseract OCR for re-running extraction on scanned PDFs
- Provider access configured in `config/models.yaml` for live planning,
  evaluation, or optimization

## Local setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and `GROQ_API_KEY` in `.env`. For direct local PowerShell
runs, set them in the current terminal before starting the API:

```powershell
$env:GEMINI_API_KEY = "your-gemini-key"
$env:GROQ_API_KEY = "your-groq-key"
```

The configured models use Gemini's OpenAI-compatible endpoint and Groq's
OpenAI-compatible endpoint, plus a local Ollama `qwen2.5:3b-instruct` model.
Ollama must be running on `127.0.0.1:11434`; run
`ollama pull qwen2.5:3b-instruct` if that model is not installed. Local model
provider-token prices are set to zero; electricity and hardware costs are not
included. Groq's GPT-OSS route uses its documented `max_completion_tokens`
parameter with low reasoning effort and hidden reasoning output. Check your
account's rate limits. The Gemini configured prices use the paid standard tier
as a conservative estimate; free-tier eligibility and quotas vary. Provider
prices are configurable in `config/models.yaml`.

## Run the API

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/v1/plan`

The service reads model and fallback routes from `config/models.yaml`. If
`config/selected.yaml` exists, it uses the optimized primary model and its
fallbacks. Per-request and total budget limits can be set with
`PER_REQUEST_CAP_USD` and `TOTAL_BUDGET_USD`.

## Evaluate and optimize

With the API running, evaluate the 21 scenarios and write
`reports/eval.csv`:

```powershell
python -m eval.run
```

Find a model combination with quality at least `0.8`, subject to a $5 total
search budget:

```powershell
python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

The optimizer screens six scenarios before full evaluation, upgrades one step
at a time, and writes `config/selected.yaml` and `reports/optimize.csv`. Its
quality score is `accuracy * (1 - hallucination_rate)`. Model price ranking
weights configured input-token costs at 80% and output-token costs at 20%.
The hard search budget is enforced through the LLM gateway.

## Python client

Install the independently packaged client and use its synchronous or
asynchronous API:

```powershell
python -m pip install .\client
```

See [client/README.md](./client/README.md) for a short example.

## Tests

```powershell
python -m unittest discover -s tests\unit -v
python -m unittest discover -s client\tests -v
```

Tests use fake providers and do not require API keys.

## Docker

Copy `.env.example` to `.env`, add any provider keys you intend to use, then
build and start the service:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The image installs Tesseract, downloads the pinned BGE embedding model during
the build, and includes the prebuilt search index. `config/` is mounted so the
optimizer can write `selected.yaml`, and `reports/` is mounted for
optimizer/evaluation outputs. Restart the planner after optimization to load
the new selection. For Ollama running on the Windows host, set the Ollama
model's `base_url` in `config/models.yaml` to
`http://host.docker.internal:11434/v1`.

To run optimization inside the container:

```powershell
docker compose run --rm planner python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

Live provider calls can incur cost; the optimizer’s `--budget-usd` is a hard
upper bound on its measured LLM spend. Confirm configured prices and model
availability before running live evaluations.
