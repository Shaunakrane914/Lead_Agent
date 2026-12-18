# Autonomous Lead Enrichment Engine

A B2B company intelligence pipeline built with **LangGraph**, **Playwright**, **Google Gemini** (with **Groq** fallback), **Tavily** (with **DuckDuckGo** fallback), **Pydantic v2**, and a **Streamlit** workspace.

Given one or more company domains, the engine dynamically crawls high-signal pages, filters boilerplate and known prompt-injection patterns into token-optimized Markdown, extracts schema-validated company profiles with source citations, discovers missing executive LinkedIn profiles, scores completeness independently from evidence reliability, and tracks per-domain tokens, estimated API costs, and execution latency.

---

## Live Deployment & Public Demo

- **Public Demo App (Streamlit Community Cloud):** https://leadagent-yujydddryavhpauukcpfpd.streamlit.app/
  - Defaults to **Public Demo Mode (Offline Replay)** using committed fixtures in `tests/fixtures/replay/` with zero secrets or API keys required.
  - **Live Mode (Restricted)** remains locked unless `APP_LIVE_ACCESS_KEY` and provider credentials are explicitly configured by the owner.
- Run the public demo with the three default targets. The current fixtures return three Postman leaders, two Supabase leaders and two Vapi leaders. The screenshots below show an earlier version.
- **Restricted Live Mode Option (Google Cloud Run):** Deploy the hardened container (`Dockerfile`) on **Google Cloud Run** with Secret Manager credentials and `APP_LIVE_ACCESS_KEY` set so public visitors cannot trigger uncontrolled Playwright crawls or paid LLM/Tavily calls.

---

## Architecture

```mermaid
flowchart LR
    U[CLI / Streamlit UI] --> V0[Domain Validator & SSRF Guard]
    V0 --> B[Bounded Async Workers]
    B --> C[LangGraph Orchestrator]
    C --> D[Playwright + DNS/Route SSRF Guard]
    D --> E{Homepage OK?}
    E -- Yes --> F[Link Discovery & DOM Cleaner]
    E -- No / Blocked --> S[Tavily / DuckDuckGo Fallback]
    F --> G[Gemini / Groq Structured Extractor]
    G --> H{Missing Fields & Budget?}
    H -- Yes --> I[Targeted Next-Page Crawl]
    I --> F
    H -- Missing Exec / LinkedIn --> S
    H -- Complete --> V[Proximity & Evidence Verifier]
    S --> V
    V --> O[JSON / CSV / HTML + Session Exports]
```

### How the pipeline makes decisions

1. Playwright renders the homepage. The crawler ranks same-site links, then adds newly discovered subpage links to the queue. A homepage has depth zero. The defaults allow three levels of discovery and six page attempts per domain. The crawler preserves common pagination keys and skips tracking parameters, fragments and visited pages.
2. The cleaner captures addresses, LinkedIn links and JSON-LD before pruning boilerplate. Removing duplicate text preserves the source of those signals. The prompt reserves space for later pages.
3. Gemini and Groq receive a JSON Schema generated from the Pydantic model used for local validation. If Groq rejects schema mode, a retry can use JSON mode with the same local checks. All six output keys are required. Unknown scalars can be null. Overviews must have two sentences. The overview and audience each need a citation. Leaders and contacts carry their own supporting excerpts.
4. The graph evaluates missing fields and verified leaders before spending more of the page or search budget. If a later extraction loses a supported summary or audience, the graph keeps the earlier value and its citation together.
5. Search requires a profile, name and employer-linked leadership role. A matching first-party reference can resolve an abbreviated profile. A copied model flag cannot independently verify a person. The output distinguishes exact source matches, punctuation-normalized text, ordered fragments and search evidence.
6. Confidence combines 55% completeness with 45% evidence reliability. Reliability balances citation quality by field, entity verification, source coverage and errors. A successful record needs an accessible homepage, supported overview and audience, plus a score of at least 0.65. A missing email remains an empty list.

## Application Screenshots

| Desktop — Target Input & Demo Workspace | Desktop — Provenance Inspector |
|---|---|
| ![Desktop Overview](docs/screenshots/desktop_overview.png) | ![Desktop Intelligence](docs/screenshots/desktop_intelligence.png) |

| Desktop — Engineering Analytics | Mobile (`390x844`) Responsive View |
|---|---|
| ![Desktop Analytics](docs/screenshots/desktop_analytics.png) | ![Mobile Overview](docs/screenshots/mobile_overview.png) |

---

## Local Installation

```bash
git clone https://github.com/Shaunakrane914/Lead_Agent.git
cd Lead_Agent

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]"
playwright install chromium
```

Configure optional live credentials (never required for **Public Demo Mode / Offline Replay**):
```bash
cp .env.example .env
```
Variables in `.env`:
- `GEMINI_API_KEY`: Primary LLM key (Google Gemini)
- `GROQ_API_KEY`: Optional fallback LLM key (Groq)
- `TAVILY_API_KEY`: Primary external search key (Tavily; falls back to DuckDuckGo when `ENABLE_SEARCH_FALLBACK=true`)
- `APP_LIVE_ACCESS_KEY`: Optional passphrase required to unlock **Live Mode** in the Streamlit frontend (leave unset to keep public deployments offline-only)

---

## Usage

### 1. Streamlit Web Interface (`app.py`)
```bash
streamlit run app.py
```
- **Public Demo Mode (default):** Runs the real LangGraph pipeline against `tests/fixtures/replay/` completely offline without API keys.
- **Live Mode (restricted):** Unlocks only when `APP_LIVE_ACCESS_KEY` and server LLM keys are configured, enforcing per-run domain caps, cooldowns, session run limits, and SSRF validation.
- **Session Isolation:** Each UI run exports artifacts inside a fresh temporary directory kept only in that user's session state so concurrent visitors never share files or outputs.

### 2. Command-Line Interface (`lead_enrichment`)
Run against the three mandatory targets (`postman.com`, `supabase.com`, `vapi.ai`):
```bash
python -m lead_enrichment
```
Run custom domains or file input sequentially/concurrently:
```bash
python -m lead_enrichment postman.com supabase.com vapi.ai --output-dir .cache/live --concurrency 1 --save-cache
python -m lead_enrichment --input-file domains.txt --concurrency 3
```

### 3. Offline Replay Modes
- **Full Offline Replay (zero network & zero API keys):**
  ```bash
  python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode full --cache-dir tests/fixtures/replay --output-dir .cache/demo
  ```
- **HTML-Only Replay (cached HTML snapshots with live LLM/search):**
  ```bash
  python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode html --cache-dir .cache --output-dir .cache/html-run
  ```

---

### Budgets and telemetry

Configure `MAX_CRAWL_DEPTH`, `MAX_PAGES_PER_DOMAIN`, `MAX_SEARCH_CALLS`, `MAX_TOKENS_PER_DOMAIN` and `DOMAIN_TIMEOUT_S` in `.env`. A token check runs before each provider attempt. Estimates use one token per four characters when usage is missing. Output length and provider tokenization can take an individual response over the budget.

- `llm_attempts` counts application-level provider attempts. `llm_calls` counts successful extractions. `llm_failures` includes rejected JSON and interruptions. `llm_cache_hits` counts replayed responses separately.
- `search_calls` counts logical queries. `search_attempts` includes provider fallback requests. A replay can process queries without making any requests.
- `estimated_prompt_tokens` includes system instructions, page metadata and repeated attempts. It excludes provider-side formatting and schema serialization. `token_savings_pct` compares estimated raw HTML and cleaned Markdown sizes only.
- Reported token totals include invalid responses with known usage. `usage_incomplete` flags missing usage or model pricing. Cost estimates use the configured rates and exclude search fees. `wall_time_s` measures the batch, while `total_duration_s` sums individual domain times.

## Docker & Cloud Deployment

### Local Docker Build & Run
```bash
docker build -t lead-enrichment-agent .

# Run Public Demo UI (offline replay works with zero env vars)
docker run -p 8501:8501 lead-enrichment-agent

# Or run CLI mode inside the same hardened container
docker run --rm --entrypoint python -v ${PWD}/output:/app/output \
  lead-enrichment-agent -m lead_enrichment postman.com supabase.com vapi.ai \
  --replay-mode full --cache-dir tests/fixtures/replay --output-dir /app/output/demo
```

### Google Cloud Run Reference Deployment
Once `gcloud` is authenticated on a billing-enabled GCP project and secrets (`GEMINI_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`, `APP_LIVE_ACCESS_KEY`) are stored in **Google Secret Manager**:
```bash
gcloud run deploy lead-enrichment-engine \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --timeout 300 \
  --concurrency 10 \
  --min-instances 0 \
  --max-instances 3 \
  --set-env-vars "ENABLE_SEARCH_FALLBACK=true,APP_MAX_DOMAINS_PER_RUN=5,APP_RATE_LIMIT_COOLDOWN_S=15" \
  --set-secrets "GEMINI_API_KEY=GEMINI_API_KEY:latest,GROQ_API_KEY=GROQ_API_KEY:latest,TAVILY_API_KEY=TAVILY_API_KEY:latest,APP_LIVE_ACCESS_KEY=APP_LIVE_ACCESS_KEY:latest"
```
**Estimated Cloud Run Cost & Resource Footprint:**
- **Container Spec:** `1 vCPU`, `2 GiB RAM` (sized for headless Chromium), `--min-instances 0` (scales to zero when idle), `--max-instances 3`.
- Billing depends on cloud and provider usage. Set spending alerts and review quotas before exposing live mode.

## Evaluation

```bash
ruff check src tests eval app.py
python -m pytest -q
python -m eval.benchmark --input output/output.json --domains postman.com supabase.com vapi.ai --require-success
```

The CLI writes to `output/` by default. Pass a different `--output-dir` to keep the [live sample](output/output.json) intact. The [evaluation report](output/evaluation.json) was generated from that sample.

### Live run on 18 December 2026

| Domain | Verified leaders | LinkedIn profiles | Public emails | Confidence | Benchmark |
|---|---:|---:|---:|---:|---:|
| Postman | 3 | 3 | 2 | 0.9943 | 85.00% |
| Supabase | 2 | 2 | 5 | 0.9924 | 88.75% |
| Vapi | 2 | 2 | 0 | 0.8799 | 70.00% |

All three domains completed successfully in 86.97 seconds with concurrency 1 and a 175-second domain timeout. The run used six successful Gemini requests, six search requests, 32,361 input and 3,361 output tokens. Estimated LLM cost was $0.00458. Mean estimated DOM reduction was 99.26%.

The **81.25% live benchmark** measures overview keyword coverage (25%), audience keyword coverage (20%), leadership precision and recall (20%), verified citation ratio (15%), LinkedIn identity checks (10%) and contact domain validity (10%). It uses all reference terms and requires full reference names. The reference set is incomplete and keyword matching misses paraphrases. A missing email receives zero for contact validity. A citation match shows that a source contains the evidence, without guaranteeing every inference from it.

The **89.58% offline benchmark** exercises curated examples in `tests/fixtures/replay/`. The fixtures have simulated model responses and search results, shortened pages and no live usage charges. Evaluate the replay with `python -m eval.benchmark --input .cache/demo/output.json --domains postman.com supabase.com vapi.ai --require-success` after running the offline command above.

## Limitations

- Some sites expose only forms. No public email was verified on the four Vapi pages visited.
- The crawler follows links within depth and page limits. It can miss content behind interactive controls, infinite scrolling or unsupported pagination parameters.
- Source checks use heuristics. Complex titles, aliases, abbreviations, translated text and stale search snippets can affect verification. Treat confidence as a heuristic score.
- Provider quotas and model availability vary. Keep live mode gated. Use offline replay for a predictable demonstration.
- AI coding assistants helped with planning, implementation, tests, review and documentation.

## 2–3 minute Loom walkthrough

Start with the terminal and the project tree visible. Hide `.env` and provider dashboards.

```bash
python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode full --cache-dir tests/fixtures/replay --output-dir .cache/demo
python -m eval.benchmark --input output/output.json --domains postman.com supabase.com vapi.ai --require-success
```

| Time | Demonstration |
|---|---|
| 0:00–0:25 | State the goal and show `cli.py`, `graph.py`, `llm.py` and `verifier.py`. Explain why navigation depends on missing evidence. |
| 0:25–0:55 | Run the first command in the terminal. Identify it as offline replay. Show the three results and open `.cache/demo/output.json`. |
| 0:55–1:30 | Show the two-sentence validation and the test where an invented CEO cannot survive an empty search. Explain why verified evidence controls the next step. |
| 1:30–2:10 | Open the separate live `output/output.json`. Show Jordan Dearsley’s first-party corroboration, Vapi’s empty contacts and the provider counters. |
| 2:10–2:40 | Run the benchmark command. Explain one missed keyword, show the QA report and describe one regression you prevented. |

The submission email should include the repository, recording and LinkedIn URLs, plus your own explicit answer to the mandatory 50% project coordination question.
