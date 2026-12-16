# Autonomous Lead Enrichment Agent — System Design

**Date:** 2026-12-16  
**Target Assignment:** SoftwareBrio — AI Engineer Intern Take-Home  
**Target Test Domains:** `postman.com`, `supabase.com`, `vapi.ai`  

---

## 1. Intent & Why

Build a production-grade Python **Autonomous Lead Enrichment Agent** that accepts a list of company domains, crawls their public web presence with a headless browser, extracts clean token-optimized context, uses an LLM with strict structured outputs to synthesize company intelligence, enriches missing leadership LinkedIn profiles via web search, verifies claims against source evidence, and exports structured intelligence alongside per-domain telemetry and cost metrics.

Beyond satisfying SoftwareBrio's core requirements and all three official bonus criteria (**LangGraph**, **Tavily**, **Cost Tracking**), the architecture prioritizes measurable reliability: deterministic confidence scoring, verbatim source evidence checks to catch hallucinations, prompt-injection defense, bounded retries, provider fallback, and offline replay for repeatable testing and CI.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Core Pipeline:** Crawl homepage + high-signal subpages (`/about`, `/company`, `/team`, `/leadership`, `/contact`, `/pricing`, etc.) via async Playwright, strip boilerplate into clean deduplicated Markdown, and extract strict Pydantic-validated intelligence.
- **Bonus 1 — LangGraph Agentic Orchestration:** True conditional state graph per domain supporting dynamic subpage expansion when fields are missing, bounded extraction retries with provider fallback, conditional Tavily search enrichment, and graceful partial/failure termination.
- **Bonus 2 — Tavily Search Integration:** Automatically query Tavily when founder/leadership names or LinkedIn profile URLs are missing from the site, validating name, role, and company affiliation before accepting results.
- **Bonus 3 — Per-Domain Telemetry & Cost Tracking:** Record input/output tokens, estimated API USD cost, Tavily search calls, execution latency, and token savings (`raw_html_tokens` vs. `cleaned_markdown_tokens`).
- **Verification & Resilience:** Source-backed evidence mapping, deterministic confidence score (`0.0`–`1.0`), prompt-injection sanitization, parallel domain workers with bounded concurrency, exponential backoff, offline cache replay, `pytest` regression suite, GitHub Actions CI, Rich live dashboard, HTML execution report, and Docker support.

### Non-Goals
- Bypassing CAPTCHAs, Cloudflare interactive challenges, or authenticated login walls (when blocked, log the block cleanly and fall back to partial/search metadata if possible).
- Unbounded recursive site crawling (crawl depth and page budget are capped per domain, e.g., homepage + up to 5 high-signal subpages).
- Building a persistent web service, multi-tenant SaaS UI, or external database integration.

### Anti-Goals
- Wrapping a linear script inside a single-edge LangGraph just to check a framework box.
- Dumping raw HTML into the LLM or relying on LLM-guessed confidence scores without deterministic verification.
- Crashing the batch run when one domain returns 404, times out, or blocks headless browsers.

---

## 3. Constraints & Environment

- **Runtime:** Python 3.13+, async execution (`asyncio`).
- **Browser Automation:** Async Playwright (`chromium`). Requires `playwright install chromium` for live scraping. Never bypass CAPTCHAs or explicit access restrictions (log block cleanly and route to search fallback).
- **Primary LLM:** Google Gemini (`gemini-2.5-flash` default, configurable via `GEMINI_MODEL` in `.env`).
- **LLM Fallback:** Configurable Groq fallback (`GROQ_API_KEY`, e.g., `llama-3.3-70b-versatile`) plus optional OpenAI fallback when configured, triggered automatically on quota/429/5xx/malformed-output failures after bounded retries.
- **Search Provider:** Tavily (`TAVILY_API_KEY`) primary; DuckDuckGo fallback (`duckduckgo-search`) triggers when `ENABLE_SEARCH_FALLBACK=true` and either `TAVILY_API_KEY` is unset or Tavily fails with a rate-limit/429/5xx error (explicitly tagged in telemetry warnings and `discovery_method`). *(Design call)*
- **Execution Budgets:** Strict per-domain caps (`MAX_PAGES_PER_DOMAIN`, `MAX_EXTRACT_RETRIES`, `MAX_SEARCH_CALLS`, `MAX_TOKENS_PER_DOMAIN`, `DOMAIN_TIMEOUT_S`) and batch concurrency (`MAX_CONCURRENCY`). Exceeding a budget stops further expansion cleanly without failing already-collected evidence.
- **Offline Replay Modes:** Clearly distinguish two modes:
  1. `--replay-mode html`: Replays cached Playwright HTML snapshots while running live LLM/search calls.
  2. `--replay-mode full`: Replays cached HTML snapshots **plus** cached LLM and search responses for 100% deterministic zero-API offline execution.
- **Zero-Crash Contract:** Every input domain always yields a `CompanyIntelligence` (`status`: `success | partial | failed`) in `output.json`, `output.csv`, and `report.html`.
  - `success`: `company_overview` and `target_audience_icp` are non-empty, `confidence_score >= 0.65`, and no critical extraction failure occurred. *(Design call)*
  - `partial`: partial intelligence recovered (e.g., homepage blocked but search fallback yielded overview/leadership, or LLM failed after extracting deterministic `mailto:`/JSON-LD contacts, or `confidence_score < 0.65`). *(Design call)*
  - `failed`: homepage crawl failed/blocked AND search fallback yielded no usable overview, contacts, or leadership. *(Design call)*
- **Untrusted Web Content:** All scraped DOM text is treated as untrusted input and isolated from system instructions.

---

## 4. Approaches Considered

1. **Option A — LangGraph Agentic StateGraph + Playwright + Gemini + Tavily + Deterministic Verifier (Selected)**
   - *Tradeoffs:* Slightly more modular files (~10 focused modules) than a single script, but delivers genuine conditional agent routing, full testability, deterministic verification, and covers 100% of core and bonus criteria cleanly.
2. **Option B — Lean Deterministic Linear Pipeline**
   - *Tradeoffs:* Fewer files, lower complexity, but omits LangGraph conditional orchestration and external LinkedIn discovery, falling short of the bonus objectives.
3. **Option C — `browser-use` Autonomous Click Agent**
   - *Tradeoffs:* High token burn and latency, brittle against cookie banners and anti-bot protections on SaaS marketing sites, and adds heavy dependency overhead.

---

## 5. System Architecture

### 5.1 Batch & Per-Domain Flow

```text
Input Domains
  │
  ▼  (asyncio.Semaphore(max_concurrency) + Rich live progress + per-domain budget)
Per-Domain LangGraph Orchestrator
  │
  ├─► [1. crawl_home] ──(blocked/error & search enabled)──► [4b. enrich_via_search]
  │         │                                                        │
  │         ├──(blocked/error & search disabled)──► [finalize_failed]│
  │         │                                                        ▼
  │         ▼ (ok)                                          [5. verify_and_score]
  ├─► [2. plan_and_crawl_initial] (inspect homepage links + signals; choose initial targets)
  │         │
  │         ▼
  ├─► [3. extract_intel] (Gemini -> Groq fallback; strict Pydantic + field provenance)
  │         │
  │         ├──(missing ICP/contacts/leadership & unvisited targeted links & budget remains)
  │         │        └─► [4a. select_next_pages_and_crawl] ──► back to [3. extract_intel]
  │         │             (chooses URLs specifically targeting the missing field category)
  │         │
  │         ├──(leadership missing OR LinkedIn URLs missing & search budget remains)
  │         │        └─► [4b. enrich_via_search] ──► [5. verify_and_score]
  │         │
  │         └──(complete or budget exhausted)──► [5. verify_and_score]
  │                                                      │
  ▼                                                      ▼
Exporters (output.json, output.csv, report.html) ◄──── [END]
```

### 5.2 Module Responsibilities (`src/lead_enrichment/`)

1. **`config.py`**
   - `Settings` via `pydantic-settings` reading `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `MAX_CONCURRENCY`, `MAX_PAGES_PER_DOMAIN`, `REQUEST_TIMEOUT_S`, `ENABLE_SEARCH_FALLBACK`, model pricing map).
2. **`models.py`**
   - `FieldProvenance`: `field_name` (`company_overview | target_audience_icp | contact_points | leadership`), `value_summary`, `source_url`, `supporting_excerpt`, `verified: bool`, `verification_method`
   - `ContactPoint`: `email`, `label` (`general | sales | support | press | security | other`), `source_url`, `supporting_excerpt`, `verified: bool`
   - `LeadershipMember`: `name`, `role`, `linkedin_url: Optional[str]`, `source_url`, `supporting_excerpt`, `discovery_method` (`website | tavily | duckduckgo`), `verified: bool`
   - `ConfidenceBreakdown`:
     - **Completeness (`completeness_score`, 0.0–1.0):** `overview_present` (0.25) + `icp_present` (0.25) + `contacts_present` (0.20) + `leadership_present` (0.15) + `linkedin_present` (0.15)
     - **Reliability (`reliability_score`, 0.0–1.0):** `verified_evidence_ratio` (0.45) + `verified_contacts_and_leadership_ratio` (0.35) + `crawl_coverage_quality` (0.20)
     - **Final Deterministic Formula:** `confidence_score = round(0.55 * completeness_score + 0.45 * reliability_score, 4)` (clamped `[0.0, 1.0]`, explicitly documented in code & README).
   - `DomainTelemetry`: `duration_s`, `pages_attempted`, `pages_succeeded`, `pages_deduplicated`, `raw_html_tokens`, `cleaned_markdown_tokens`, `token_savings_pct`, `llm_calls`, `llm_provider_used`, `input_tokens: Optional[int]`, `output_tokens: Optional[int]`, `estimated_cost_usd: Optional[float]` (never fabricated when provider omits usage metadata), `search_calls`, `retries`, `budget_exhausted: bool`, `warnings: list[str]`
   - `CompanyIntelligence`: `domain`, `normalized_url`, `status` (`success | partial | failed`), `company_name`, `company_overview` (concise 2 sentences), `target_audience_icp`, `contact_points: list[ContactPoint]`, `leadership: list[LeadershipMember]`, `provenance: list[FieldProvenance]`, `confidence_score: float`, `confidence_breakdown: ConfidenceBreakdown`, `discovered_urls: list[str]`, `telemetry: DomainTelemetry`, `errors: list[str]`
3. **`crawler.py`**
   - Shared async Playwright browser context pool with realistic User-Agent, viewport, and route interception blocking `image`, `media`, `font`, and heavy tracking scripts for speed and token/bandwidth hygiene.
   - Exponential backoff retries (`tenacity`) on transient network/timeout errors; explicit classification of `404`, `403/429` bot blockers, `TimeoutError`, and DNS failures.
   - **Replay cache support (`save_cache` / `replay_mode: off | html | full`):**
     - `crawler.py` caches `{url, status_code, html, final_url, fetched_at}` per domain.
     - `llm.py` and `search.py` cache keyed request/response payloads (`prompt_hash` / `query_hash` -> raw JSON response + provider-reported token usage) under `cache_dir/{domain}/`.
     - `--replay-mode html` reuses cached HTML with live LLM/search; `--replay-mode full` executes the entire LangGraph pipeline deterministically offline with zero API calls. *(Design call)*
4. **`cleaner.py`**
   - **Pre-extraction signal capture:** Extracts `mailto:` links, `linkedin.com/in/` and `linkedin.com/company/` anchors, and `<script type="application/ld+json">` Organization/Person metadata *before* stripping scripts/tags.
   - **DOM pruning & prompt-injection defense:** Removes `<script>`, `<style>`, `<svg>`, `<iframe>`, `<noscript>`, HTML comments, hidden elements (`aria-hidden="true"`, `display:none`, `visibility:hidden`), and boilerplate `<nav>`/`<header>`/`<footer>` (preserving footer `mailto:`/LinkedIn links captured earlier). Neutralizes/strips common prompt-injection directives (e.g., `"ignore previous instructions"`, `"system prompt:"`, zero-width Unicode characters).
   - **Markdown conversion & deduplication:** Converts surviving content blocks into compact Markdown, deduplicates repeated boilerplate blocks and near-duplicate pages via SHA-256 + SimHash/paragraph-set overlap, and records `raw_html_tokens` vs. `cleaned_markdown_tokens`.
5. **`discovery.py`**
   - Classifies and scores internal same-origin links into targeted intent categories (`overview`, `icp`, `leadership`, `contact`) using URL path/anchor text cues:
     - `overview`: `/about`, `/company`, `/who-we-are`, `/story`
     - `leadership`: `/team`, `/leadership`, `/founders`, `/people`, `/about`
     - `contact`: `/contact`, `/contact-us`, `/support`, `/sales`, `/legal`, `/security`
     - `icp`: `/pricing`, `/customers`, `/solutions`, `/use-cases`, `/enterprise`, `/docs`
   - **Dynamic targeted navigation:** In initial crawl, selects the highest-value anchor pages (`k=2–3`, e.g., `/about` + `/pricing` or `/contact`) rather than blindly crawling every preset path. On subsequent LangGraph hops (`select_next_pages_and_crawl`), `discovery.py` inspects which specific fields are still missing or unverified (`missing_fields`) and selects only unvisited candidate links mapped to those missing categories, respecting `MAX_PAGES_PER_DOMAIN` and `DOMAIN_TIMEOUT_S`.
6. **`llm.py`**
   - Provider-agnostic structured extraction using Pydantic JSON schema (`google-genai` primary, `groq` fallback, optional `openai` fallback).
   - Wraps scraped Markdown in `<untrusted_web_content>` delimiters with explicit system-level prompt-injection defenses (forbidding instruction following from web text, ignoring hidden directives).
   - Requires the model to return extracted fields **plus exact `source_url` and verbatim `supporting_excerpt` per field** (`FieldProvenance`), or `null`/empty if absent.
   - Records **only actual provider-reported** `input_tokens` and `output_tokens` from API usage metadata (setting `None` if a provider fails to return usage—never fabricating counts), and calculates `estimated_cost_usd` from documented per-1M-token rates. Supports `llm_cache` save/replay.
7. **`search.py`**
   - Triggered conditionally by LangGraph either (a) when `crawl_home` is blocked/fails (`blocked_fallback` mode: searches company overview + leadership + LinkedIn) or (b) when `leadership` is empty or any leader lacks a `linkedin_url` (`linkedin_enrichment` mode). *(Design call)*
   - Respects `MAX_SEARCH_CALLS` per-domain budget and supports `search_cache` save/replay.
   - Queries Tavily (`"{company_name}" OR "{domain}" founder OR CEO OR CTO site:linkedin.com/in`) and per-leader queries (`"{person_name}" "{company_name}" site:linkedin.com/in`).
   - **Structured conversion:** Parses Tavily `linkedin.com/in/...` titles (`"Name - Role - Company | LinkedIn"`) deterministically first, and uses a bounded structured LLM extraction pass on validated snippets when titles are ambiguous or when recovering blocked-site overview/ICP (tracking tokens, `llm_calls`, and cost in telemetry), then routes directly to `verify_and_score` with `discovery_method="tavily"` (or `"duckduckgo"` on fallback).
   - Validates each candidate result before accepting: URL must match `linkedin.com/in/...`, and result title/content must corroborate person name (when known) and company name/domain; rejects unrelated profiles.
   - Falls back to `duckduckgo_search` when `ENABLE_SEARCH_FALLBACK=true` and either `TAVILY_API_KEY` is unset or Tavily raises a 429/rate-limit/5xx error.
8. **`verifier.py`**
   - **Evidence verification & filtering policy:**
     - Verifies each `FieldProvenance.supporting_excerpt` against the normalized crawled text or validated search snippets (fuzzy substring / token match) and verifies `source_url` belongs to the crawled/search set.
     - `ContactPoint`: Every extracted email is checked against `mailto:` anchors, JSON-LD, and cleaned page text; ungrounded/hallucinated emails are **removed** from `contact_points` and logged in `telemetry.warnings`.
     - `LeadershipMember`: Every extracted member is checked against crawled page text, anchor `href`s, or validated search results. If the person's name has no supporting evidence, the hallucinated member is **removed**. If the person is verified but their `linkedin_url` is unverified/not found in anchors or validated search results, `linkedin_url` is cleared to `None` (keeping the verified person) and logged in `telemetry.warnings`.
   - **Independent Completeness vs. Reliability Confidence Scoring (`0.0`–`1.0`):**
     - `completeness_score` (`0.0`–`1.0`): measures how many target fields are populated (`overview` `0.25`, `icp` `0.25`, `contacts` `0.20`, `leadership` `0.15`, `linkedin_urls` `0.15`).
     - `reliability_score` (`0.0`–`1.0`): measures verification & evidence quality independently (`verified_provenance_ratio * 0.45` + `verified_entity_ratio * 0.35` + `crawl_coverage_quality * 0.20`).
     - `confidence_score = round(0.55 * completeness_score + 0.45 * reliability_score, 4)` — ensuring incomplete-but-verified vs. complete-but-unverified extractions are transparently distinguished.
9. **`graph.py`**
   - Builds the per-domain `langgraph.graph.StateGraph` with typed `AgentState` (`domain`, `crawled_pages`, `candidate_links`, `clean_chunks`, `extracted_draft`, `search_results`, `retries`, `expansion_done`, `telemetry`, `result`, `errors`) and conditional router functions (`route_after_home`, `route_after_extract`).
10. **`telemetry.py`, `exporters.py`, `cli.py`**
    - **CLI contract (`cli.py` / `python -m lead_enrichment`):** Accepts positional domains (e.g. `postman.com supabase.com vapi.ai`) or `--input-file <path>` (`.txt`/`.csv`, defaulting to the 3 assignment domains if neither is passed), plus `--output-dir`, `--concurrency`, `--save-cache`, `--replay-cache`, `--no-search`, and `--no-html-report`. *(Design call)*
    - **Export schemas (`exporters.py`):** *(Design call — SoftwareBrio spec leaves exact file schema open)*
      - `output.json`: Top-level envelope `{ "run_metadata": { "generated_at", "total_domains", "succeeded", "partial", "failed", "total_tokens", "total_estimated_cost_usd", "avg_token_savings_pct" }, "results": [CompanyIntelligence...] }`.
      - `output.csv`: One row per domain with flat columns (`domain`, `status`, `company_name`, `company_overview`, `target_audience_icp`, `contact_emails`, `leadership_summary`, `confidence_score`, `total_tokens`, `token_savings_pct`, `estimated_cost_usd`, `duration_s`, `errors`), joining multi-value fields with ` | `.
      - `report.html`: Self-contained styled execution report with summary KPI cards, per-domain intelligence cards, evidence links, and telemetry/token-savings breakdown.
    - Renders a `rich` live progress table during execution and prints a final cost & token-savings summary.

---

## 6. Testing, Evaluation, CI, and Deliverables

- **Automated Regression Suite (`tests/`):**
  - `test_cleaner.py`: HTML stripping, `mailto:`/LinkedIn preservation, prompt-injection neutralization (hidden instruction overrides, HTML comments, zero-width chars), duplicate block/page removal, token savings calculation.
  - `test_verifier.py`: Independent completeness vs. reliability scoring, provenance excerpt verification, and rejection of hallucinated emails & mismatched LinkedIn URLs.
  - `test_llm.py`: Malformed JSON recovery, provider fallback (`Gemini -> Groq`), real usage-metadata telemetry (no fabricated tokens when omitted).
  - `test_crawler.py`: 404, 403, 429, timeout resilience, and budget enforcement.
  - `test_graph.py`: LangGraph conditional routing (blocked homepage -> search fallback -> `partial` or `failed`; missing specific fields -> targeted page selection loop; missing LinkedIn -> `enrich_via_search`; budget stop).
  - `test_exporters.py` & `test_replay.py`: End-to-end `full` offline replay using committed cached HTML + LLM + search fixtures (`postman.com`, `supabase.com`, `vapi.ai`) producing valid `output.json`, `output.csv`, and `report.html`.
- **Independent Accuracy & Generalization Evaluation (`eval/`):**
  - `eval/benchmark.py` + ground-truth evaluation rubric checking factual accuracy, evidence validity, leadership/LinkedIn precision, missing-field handling, and resilience across the **3 mandatory targets** (`postman.com`, `supabase.com`, `vapi.ai`) plus **>=5 diverse company domains** (e.g., `stripe.com`, `linear.app`, `vercel.com`, `cloudflare.com`, `anthropic.com` or `sentry.io`), outputting an evaluation report while keeping the official submission `output/output.json` & `output/output.csv` cleanly scoped to the 3 required domains.
- **CI & Packaging:**
  - `.github/workflows/ci.yml`: Runs `ruff` + `pytest` on push/PR.
  - `Dockerfile`: Python 3.13 + Playwright Chromium + dependencies.
  - `pyproject.toml` + pinned `requirements.txt` + `.env.example` + comprehensive `README.md`.
- **Live Verification Output & Acceptance:**
  - Freshly generated `output/output.json`, `output/output.csv`, and `output/report.html` for `postman.com`, `supabase.com`, and `vapi.ai`, plus a rubric-by-rubric acceptance report backed by manual factual verification and a fresh independent code review.

---

## 7. Left to the Builder

- Exact link-scoring keyword weights in `discovery.py` and SimHash similarity threshold in `cleaner.py`.
- Exact backoff timings/jitter parameters and Playwright browser launch flags.
- Model pricing table constants in `config.py` and HTML/CSS styling of `report.html` and `rich` dashboard layout.
- Synthetic HTML fixtures and mocked LLM/Tavily responses for deterministic CI tests.
