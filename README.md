# Nubra Compliance Planner

A retrieval-grounded compliance planning API built around the provided SEBI and
exchange circular corpus. It uses cleaned, page-aware passages, hybrid BM25 and
local-embedding retrieval, supersession filtering, and a four-stage
understand/retrieve/draft/verify pipeline.

## Requirements

- Python 3.11 or newer
- Tesseract OCR with the English language data for re-running extraction on scanned PDFs
- Provider access configured in `config/models.yaml` for live planning,
  evaluation, or optimization

## Local setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For a local checkout, generate the page data and search index from
`documents\` before starting the API:

```powershell
python -m ingest.extract
python -m ingest.clean
python -m ingest.chunk
python -m ingest.build_index
```

The Docker build runs these same ingestion steps automatically.
For Doc 16, extraction removes text marked with strikethrough and keeps
underlined insertions. The latest extraction report resolves tracked changes
on all 244 pages, with six low-text pages manually reviewed and transcribed or
confirmed as having no current text. The document is still marked
`uncertain` in the supersession map and excluded from current-source answers
until its legal status as a final, authoritative source is confirmed.
On Windows, extraction detects Tesseract in `C:\Program Files\Tesseract-OCR`
when it is not on `PATH`. For other install locations or operating systems,
set `TESSDATA_PREFIX` to the directory containing `eng.traineddata`.

Set the keys for the configured cloud providers in `.env`. For direct local
PowerShell runs, set the keys in the current terminal before starting the API:

```powershell
$env:GEMINI_API_KEY = "your-gemini-key"
$env:GROQ_API_KEY = "your-groq-key"
$env:MISTRAL_API_KEY = "your-mistral-key"
$env:NVIDIA_API_KEY = "your-nvidia-key"
```

The local route is Ollama `qwen3:4b`, selected for this laptop's 8 GB RAM and
4 GB RTX 3050 Laptop GPU. To provision it yourself, install Ollama and run
`ollama pull qwen3:4b`; this project does not download or start it. The default routes use the local model first for understanding and verification,
and as a draft fallback. If Ollama is unavailable, the configured cloud models
remain in the fallback routes. Docker Compose points the planner to the host Ollama service;
direct Windows runs use `http://127.0.0.1:11434/v1`.

Models use the assignment's model-list format. Each entry uses `id`, `api`
(`openai` or `anthropic`), `base_url`, `api_key_env`, `model`,
`price_per_million_tokens` (`input` and `output`), and `limits`
(`requests_per_minute` and `tokens_per_minute`). Routes refer to each entry's
`id`. For example:

```yaml
models:
  - id: small-fast
    api: openai
    base_url: https://provider.example/v1
    api_key_env: SMALL_FAST_KEY
    model: provider-model-name
    price_per_million_tokens: {input: 0.15, output: 0.60}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
    # Optional; omitted by default for models that reject temperature.
    send_temperature: true
```

The gateway defaults to omitting `temperature` unless a model explicitly opts
in. Groq's GPT-OSS route uses `max_completion_tokens`, low reasoning effort,
and hidden reasoning output. Provider timeouts immediately advance to the next
configured model instead of spending the retry budget on the unresponsive
model; the default per-model timeout is 30 seconds. Configured limits are conservative local
admission ceilings, not a claim about a provider account's actual quota.
Confirm provider pricing and account limits before live use. The current model
configuration includes Gemini, Groq, Mistral, and NVIDIA-compatible routes.

## Run the API

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/v1/plan`

The service reads model and fallback routes from `config/models.yaml`. It uses
`config/selected.yaml` only when that file records a passing full evaluation;
pending or best-effort selections are ignored. Per-request and total budget limits can be set with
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
The hard search budget is enforced through the LLM gateway. The default service
limits are a $5 total budget and a $1 per-request cap; `.env` values override
these defaults.

The evaluation report defines coverage as required-point text matches before
evidence checking. Accuracy awards a required point only when its answer text
matches and its cited, current-source quote contains the point's configured
evidence phrases; it subtracts forbidden-answer violations. A valid citation
to another page in the expected source document can receive credit when the
quote itself supports the point.
Hallucination rate counts plan/restriction items whose quote is absent, invalid,
superseded, or fails the configured evidence check. These deterministic checks
require text-layer quotes to match verbatim after whitespace and case
normalization; OCR pages allow only a bounded fuzzy comparison for recognition
errors. They do not prove full semantic entailment, so the reported
hallucination rate is not a substitute for human review.

`eval/example_answers.json` contains three curated, source-cited reference
answers to the assignment examples. They are static reference material, not
outputs from a live model or evaluation results. Tests validate their cited
quotes against the page index.

Cost uses reported token usage and configured model prices; provider attempts
without usage metadata are charged at the reserved upper-bound estimate by the
gateway.
latency is the measured end-to-end API request time, summarized with p50 and
p95 percentiles. The evaluator attempts every scenario, records failed
responses as zero-accuracy rows, and continues. API errors report request spend in the
`X-Request-Cost-USD` response header without changing the JSON error shape.
Known failure costs are included in the average; requests without a reported
cost have blank per-request cost cells and are counted separately as unknown,
not as zero-cost calls.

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

1. Copy `.env.example` to `.env` and add your provider keys:

```powershell
Copy-Item .env.example .env
```

2. Start the service with a single command:

```powershell
docker compose up --build
```

That’s it — the image installs Tesseract OCR, downloads the pinned BGE
embedding and cross-encoder reranker models, extracts and indexes the included
source documents during the build, and starts the API on `http://localhost:8000`.
The `.env` file is optional for startup; add provider keys there for live
planning requests.

`config/` is mounted so the optimizer can write `selected.yaml`, and `reports/` is mounted for optimizer/evaluation outputs and the local optimizer response
cache. The cache stores prompts and model responses in SQLite; keep it local if
those inputs may contain sensitive information. Restart the planner after
optimization to load the new selection.

To run optimization inside the container:

```powershell
docker compose run --rm planner python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

Live provider calls can incur cost; the optimizer’s `--budget-usd` is a hard upper bound on its measured LLM spend. Confirm configured prices and model availability before running live evaluations.
