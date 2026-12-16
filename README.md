# Autonomous Lead Enrichment Agent

A modular Python AI agent built with **LangGraph**, **Playwright**, **Google Gemini** (with **Groq** fallback), **Tavily** (with **DuckDuckGo** fallback), and **Pydantic** that autonomously crawls target company domains, strips HTML into token-optimized Markdown, extracts verified intelligence with field-level provenance, and reports per-domain telemetry and API cost.

---

## Architecture

```mermaid
flowchart LR
    A[Target Domains] --> B[Parallel Async Workers]
    B --> C[LangGraph Orchestrator]
    C --> D[Playwright Crawler]
    D --> E{Home OK?}
    E -- Yes --> F[Initial Link Discovery & DOM Cleaner]
    E -- No / Blocked --> S[Tavily / DDG Fallback]
    F --> G[Gemini / Groq Structured Extractor]
    G --> H{Missing Fields & Budget?}
    H -- Yes --> I[Targeted Next-Page Crawl]
    I --> G
    H -- Missing LinkedIn --> S
    H -- Complete --> V[Evidence Verifier & Independent Scorer]
    S --> V
    V --> O[output.json / output.csv / report.html]
```

### Key Capabilities
- **Conditional LangGraph Agent:** Inspects missing fields (`company_overview`, `target_audience_icp`, `contact_points`, `leadership`) and dynamically selects unvisited high-signal pages (e.g., `/team`, `/pricing`, `/contact`) rather than blindly crawling fixed URLs.
- **Token-Optimized DOM Cleaning & Injection Defense:** Captures `mailto:`, `linkedin.com/in/`, and JSON-LD metadata before stripping `<script>`, `<style>`, `<svg>`, hidden elements, comments, and nav/footer boilerplate. Neutralizes prompt-injection payloads and deduplicates near-duplicate pages via SHA-256 + 64-bit SimHash.
- **Provider Resilience:** Primary `gemini-3.5-flash-lite` via `google-genai` (with automatic rotation across `gemini-3.7-flash` / `gemini-3.8-flash` on 429/503), automatic retry on malformed JSON/transient failures, automatic fallback to Groq (`qwen/qwen3.8-27b`), and bounded Tavily -> DuckDuckGo fallback for missing founder LinkedIn profiles.
- **Field-Level Provenance & Independent Scoring:** Every extracted field carries a `source_url` and verbatim `supporting_excerpt`. Ungrounded emails or fabricated LinkedIn URLs are dropped/cleared. Final confidence separates **Completeness** (`0.55` weight) from **Evidence Reliability** (`0.45` weight):
  `confidence_score = 0.55 * completeness_score + 0.45 * reliability_score`.
- **Full vs. HTML-Only Offline Replay:**
  - `--replay-mode html`: Replays cached Playwright HTML snapshots with live LLM/search calls.
  - `--replay-mode full`: Replays cached HTML, LLM, and search responses completely offline (zero API keys required).
- **Per-Domain Telemetry & Cost Tracking:** Records **actual provider-reported** input/output tokens (never fabricated when omitted), estimated USD cost, search calls, latency, and DOM token savings (`%`).

---

## Setup

### 1. Install Dependencies & Playwright Browser
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
playwright install chromium
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Populate `.env`:
- `GEMINI_API_KEY`: Primary LLM key (Google Gemini)
- `GROQ_API_KEY`: Optional fallback LLM key (Groq)
- `TAVILY_API_KEY`: Primary search enrichment key (Tavily; falls back to DuckDuckGo if `ENABLE_SEARCH_FALLBACK=true`)

---

## Usage

Run against the 3 default targets (`postman.com`, `supabase.com`, `vapi.ai`):
```bash
python -m lead_enrichment
```

Custom domains or file input:
```bash
python -m lead_enrichment postman.com supabase.com vapi.ai --output-dir output --save-cache
python -m lead_enrichment --input-file domains.txt --concurrency 3
```

Offline replay modes:
```bash
# Replay committed offline fixtures (zero network/API keys)
python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode full --cache-dir tests/fixtures/replay --output-dir output

# Replay cached HTML only, running live LLM & search
python -m lead_enrichment postman.com supabase.com vapi.ai --replay-mode html --cache-dir .cache
```

Run tests & independent evaluation:
```bash
pytest -v
python -m eval.benchmark --input output/output.json --ground-truth eval/ground_truth.json
```

Docker:
```bash
docker build -t lead-enrichment-agent .
docker run --env-file .env -v $(pwd)/output:/app/output lead-enrichment-agent
```

---

## Output Artifacts
- `output/output.json`: Full structured `RunReport` including `run_metadata` and per-domain `CompanyIntelligence` (`provenance`, `confidence_breakdown`, `telemetry`).
- `output/output.csv`: Flattened tabular view (one row per domain) for Excel/Sheets.
- `output/report.html`: Self-contained HTML execution report with KPI summary and provenance details.
- `docs/QA_REPORT.md`: Engineering QA report covering defects found during testing, root causes, regression tests, and release readiness.

---

## 2–3 Minute Loom Walkthrough Guide
1. **0:00–0:40 (Architecture):** Walk through `src/lead_enrichment/graph.py`, `cleaner.py`, and `verifier.py`—highlight conditional LangGraph routing, prompt-injection sanitization, and independent completeness vs. reliability scoring.
2. **0:40–1:40 (Live Execution):** Run `python -m lead_enrichment postman.com supabase.com vapi.ai` in the terminal showing the live Rich dashboard, token savings, and cost summary table.
3. **1:40–2:30 (Outputs & Evaluation):** Open `output/output.json`, `output/report.html`, and `pytest -v` / `eval/benchmark.py` results showing verified provenance and resilience handling.
