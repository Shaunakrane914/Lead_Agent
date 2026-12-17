# Autonomous Lead Enrichment Engine

A production-oriented B2B company intelligence pipeline built with **LangGraph**, **Playwright**, **Google Gemini** (with **Groq** fallback), **Tavily** (with **DuckDuckGo** fallback), **Pydantic v2**, and a **Streamlit** workspace.

Given one or more company domains, the engine dynamically crawls high-signal pages, strips boilerplate and prompt-injection payloads into token-optimized Markdown, extracts schema-validated company profiles with verbatim provenance, discovers missing executive LinkedIn profiles, scores completeness independently from evidence reliability, and tracks per-domain tokens, estimated API costs, and execution latency.

---

## Deployment Status & Public Demo Note

- **Interactive Web App (`app.py`):** Verified locally via Playwright on desktop (`1440x900`) and mobile (`390x844`), `streamlit.testing.v1.AppTest`, and containerized in `Dockerfile` (tested cleanly via GitHub Actions Docker healthcheck smoke job on `ubuntu-latest`).
- **Cloud Hosting:** Neither Google Cloud Run billing/CLI (`gcloud`) nor an authenticated Streamlit Cloud deploy webhook is pre-provisioned in the local workspace, and no paid cloud resources were enabled automatically.
  - **Free Public Offline Demo Option (Streamlit Community Cloud):** Connect `Shaunakrane914/Lead_Agent` (`main`, main file `app.py`) on [share.streamlit.io](https://share.streamlit.io). `app.py` bootstraps `src/` automatically for `pip install -r requirements.txt` environments, starts with zero secrets, defaults to **Public Demo Mode (Offline Replay)** using `tests/fixtures/replay/`, and keeps Live Mode disabled unless `APP_LIVE_ACCESS_KEY` and API keys are explicitly configured in app Secrets.
  - **Restricted Live Mode Option:** Deploy the hardened container (`Dockerfile`) on **Google Cloud Run** with Secret Manager credentials and `APP_LIVE_ACCESS_KEY` set so public visitors cannot trigger uncontrolled Playwright crawls or paid LLM/Tavily calls.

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
    F --> G[Gemini -> Groq Structured Extractor]
    G --> H{Missing Fields & Budget?}
    H -- Yes --> I[Targeted Next-Page Crawl]
    I --> G
    H -- Missing Exec / LinkedIn --> S
    H -- Complete --> V[Proximity & Evidence Verifier]
    S --> V
    V --> O[JSON / CSV / HTML + Session Exports]
```

### Key Engineering Capabilities
- **Conditional LangGraph State Machine:** Inspects missing fields (`company_overview`, `target_audience_icp`, `contact_points`, `leadership`), dynamically prioritizes unvisited high-signal pages (`/company`, `/about`, `/team`, `/pricing`, `/contact`), triggers external search when leadership or executive coverage is incomplete, and emits real-time `PipelineEvent` node transitions.
- **DOM Optimization & Injection Defense:** Captures `mailto:`, `linkedin.com/in/`, and JSON-LD metadata before stripping `<script>`, `<style>`, `<svg>`, hidden nodes, HTML comments, and nav/footer boilerplate. Neutralizes prompt-injection payloads, deduplicates pages via SHA-256 + 64-bit SimHash, and achieved **99.31% mean estimated DOM token reduction** (`1 - cleaned_markdown_tokens / raw_html_tokens`, where `raw_html_tokens = ceil(len(raw_html)/4)` includes SSR hydration scripts/CSS/SVG payloads) across the three mandatory live targets.
- **SSRF & Secret Hygiene:** Enforces HTTP/HTTPS schemes, IPv4/IPv6 private/loopback/link-local/CGNAT/mapped-IP checks, DNS pre-resolution checks, Playwright subrequest `route` interception, redirect validation, `server_addr()` DNS-rebinding protection, and credential scrubbing before storing or rendering error messages.
- **Provider Resilience & Telemetry:** Primary `gemini-3.5-flash-lite` (`google-genai`) with automatic fallback across `gemini-3.7-flash`, `gemini-3.8-flash`, and Groq (`qwen/qwen3.8-27b`), plus Tavily -> DuckDuckGo search fallback. Records actual provider-reported input/output tokens (`N/A` if omitted, never fabricated), estimated LLM USD cost, retries, and wall-clock latency.
- **Proximity Provenance & Independent Scoring:** Verifies leadership roles in close proximity (same block/window or JSON-LD entity) on the cited source URL, drops hallucinated emails/URLs, and separates **Completeness** (`0.55` weight) from **Evidence Reliability** (`0.45` weight):
  `confidence_score = 0.55 * completeness_score + 0.45 * reliability_score`.

---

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
python -m lead_enrichment postman.com supabase.com vapi.ai --output-dir output --concurrency 1 --save-cache
python -m lead_enrichment --input-file domains.txt --concurrency 3
```

### 3. Offline Replay Modes
- **Full Offline Replay (zero network & zero API keys):**
  ```bash
  python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode full --cache-dir tests/fixtures/replay --output-dir output
  ```
- **HTML-Only Replay (cached HTML snapshots with live LLM/search):**
  ```bash
  python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode html --cache-dir .cache
  ```

---

## Docker & Cloud Deployment

### Local Docker Build & Run
```bash
docker build -t lead-enrichment-agent .

# Run Public Demo UI (offline replay works with zero env vars)
docker run -p 8501:8501 lead-enrichment-agent

# Or run CLI mode inside the same hardened container
docker run --rm --entrypoint python -v ${PWD}/output:/app/output \
  lead-enrichment-agent -m lead_enrichment postman.com supabase.com vapi.ai \
  --replay-mode full --cache-dir tests/fixtures/replay --output-dir /app/output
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
- **Operating Cost:** Scale-to-zero Cloud Run tiers stay at/near **\$0/month** under light recruiter demo traffic within GCP monthly free grants (`180k vCPU-sec`, `360k GiB-sec`), while Cloud Billing alerts (\$5 / \$10 thresholds) + `max-instances=3` + `APP_LIVE_ACCESS_KEY` prevent surprise compute or API bills. Live 3-domain LLM inference averaged **\$0.0217** (`$0.0072/domain` using Gemini/Groq reported tokens; Tavily search calls excluded).

---

## Evaluation Methodology & Results

Run the automated test suite and evaluation benchmark:
```bash
ruff check src tests eval app.py
pytest -v
python -m eval.benchmark --input output/output.json --ground-truth eval/ground_truth.json
```

### Live Mandatory 3-Domain Run (`output/output.json`)
- **Completion & Resilience:** `input_to_output_completion_rate: 1.0`, `successful_enrichment_rate: 1.0` (`3/3`), `partial_recovery_rate: 0.0`, `failure_rate: 0.0`, `unhandled_exception_rate: 0.0`
- **Weighted Benchmark Score:** `0.9389` (`postman.com: 1.0000`, `supabase.com: 0.9167`, `vapi.ai: 0.9000`)
- **Leadership & Provenance:** `avg_leadership_recall: 1.0`, `avg_leadership_precision: 1.0`, `avg_linkedin_validity: 1.0`, `avg_provenance_validity: 1.0`, `avg_contact_validity: 0.6667` (Vapi publishes JS contact forms rather than public `mailto:` links)
- **Telemetry:** Mean DOM token reduction `99.31%`, total duration `152.26s`, total LLM calls `4`, total search calls `5`, provider fallback used cleanly across `3/3` domains when Gemini free-tier `429`/`503` quotas triggered Groq fallback.

> **Important Evaluation Caveat:** `weighted_benchmark_score` is an automated regression heuristic combining overview/ICP keyword recall, known-leader precision/recall, handle/evidence LinkedIn identity checks, email-domain matching, and verified provenance ratio. It is **not** equivalent to independent human factual auditing.

---

## Known Limitations & Security Considerations

- **No Public `mailto:` Emails:** Domains relying exclusively on interactive forms or JS widgets (e.g., `vapi.ai`) legitimately return `contact_points: []` rather than guessing unverified addresses.
- **Aggressive DOM Pruning Trade-offs:** Boilerplate pruning removes `<nav>`, `<header>`, and `<footer>` blocks after extracting `mailto:` links, `linkedin.com/in/` anchors, and JSON-LD schemas. Plain-text details placed exclusively in footers without `mailto:` anchors or inside bare non-semantic `<div>`/`<span>` cards mixed with `<p>`/`<h*>` content can be skipped and are compensated via JSON-LD and Tavily fallback.
- **Free-Tier LLM Rate Limits:** Parallel multi-domain runs against free-tier Gemini (`20 req/day` on `gemini-3.8-flash`) and Groq TPM caps can trigger `429`/`503` rotation; `--concurrency 1` avoids burst TPM throttling.
- **No Unauthenticated Cloud Live Crawling:** Live Playwright execution in the web app must remain gated behind `APP_LIVE_ACCESS_KEY` on public hosts to prevent SSRF probing and unbounded API quota consumption.
- **AI Assistance Disclosure:** Architecture planning, implementation, QA test automation, and frontend scaffolding were developed with AI engineering coding-assistant assistance (`Antigravity`), with every defect, security control, test, and live output audited and verified directly against real execution logs.

---

## 2–3 Minute Loom Walkthrough Script

1. **0:00–0:25 — Problem & Architecture:** Show `README.md` Mermaid diagram and explain why B2B lead enrichment fails with naive scrapers (JS-heavy pages, giant HTML token bills, hallucinated LinkedIn profiles, no provenance) and how LangGraph + Playwright + Gemini/Groq + Tavily/DDG solves it cleanly.
2. **0:25–1:05 — Interactive UI & Offline Demo (`app.py`):** Open the Streamlit UI in **Public Demo Mode**, click **Load Mandatory 3** -> **Run Public Demo (Offline Replay)**, highlight real-time LangGraph node transitions, open **Company Intelligence** -> **Source Provenance Inspector** (show verbatim excerpts + Completeness vs. Reliability breakdown), and switch to **Engineering Analytics** (show DOM token savings, latency, and estimated costs).
3. **1:05–1:50 — Core Engineering & Resilience:** Briefly show `src/lead_enrichment/graph.py` (conditional targeted discovery), `security.py` / `crawler.py` (DNS/IPv6/subrequest/rebinding SSRF guard + secret redaction), `llm.py` (Gemini -> Groq fallback without blacklisting transient timeouts), and `verifier.py` (name+role proximity corroboration).
4. **1:50–2:30 — QA, CI & Benchmark:** Show `pytest -v` (`63/63` passing), `eval/benchmark.py` results (`output/output.json`), green GitHub Actions CI (`ruff`, tests, offline replay, Docker healthcheck), and `docs/QA_REPORT.md` documenting real defects discovered and fixed (such as transient timeout blacklisting and Supabase executive-gap search).
5. **2:30–2:50 — Ownership & Limitations:** Close with known constraints (sites without `mailto:`, free-tier quota limits, keyword-benchmark caveats) and alignment with SoftwareBrio's 50% AI engineering / 50% QA delivery role.
