# Engineering QA & Release Readiness Report

**Project:** Autonomous Lead Enrichment Agent  
**Target Assignment:** SoftwareBrio — AI Engineer Intern Take-Home  
**Test Suite:** `45/45` passing (`pytest -v`), `ruff check src tests eval` clean (`0` errors)  
**Live Evaluation (3 Mandatory Targets):** `overall_accuracy: 0.9667`, `avg_leadership_recall: 1.0`, `avg_leadership_precision: 1.0`, `avg_provenance_validity: 1.0`, `resilience_rate: 1.0`

---

## 1. Defects Discovered & Resolved

| ID | Component | Symptom Observed | Root Cause | Fix & Regression Test |
|---|---|---|---|---|
| **QA-01** | `crawler.py` | Live Playwright navigation timeouts skipped `tenacity` exponential backoff (`retries=0`). | `playwright.async_api.TimeoutError` inherits from `playwright._impl._errors.Error`, not built-in Python `TimeoutError`. | Added `PlaywrightError` to `AsyncRetrying` retryable tuple. Pinned by `test_crawler_retries_playwright_native_timeout_error`. |
| **QA-02** | `verifier.py` & `search.py` | Unverified LLM search-snippet extractions or rejected namesake profiles could be accepted as `verified=True`. | `verifier.py` pre-populated `known_linkedin_urls` from unverified `search_leaders`; `search.py` forwarded unfiltered snippets to `extract_from_search_snippets`. | Removed unverified `search_leaders` pre-population; filtered snippets through `validate_linkedin_candidate` before LLM fallback. Pinned by `test_search_rejects_namesake_even_when_llm_snippet_fallback_runs` & `test_verifier_rejects_unverified_search_leader_not_in_corpus`. |
| **QA-03** | `graph.py` | Mid-graph wall-clock timeout (`DOMAIN_TIMEOUT_S`) discarded already-extracted overview/pages/tokens and returned an empty `failed` record. | `compiled.ainvoke(...)` discarded intermediate state on `asyncio.CancelledError`/`TimeoutError`. | Switched to `compiled.astream(..., stream_mode="values")` updating a `latest_state` snapshot per node, running `verify_and_score` with `budget_exhausted=True` on timeout. Pinned by `test_graph_timeout_mid_run_preserves_partial_state_and_telemetry`. |
| **QA-04** | `llm.py` | `gemini-2.5-flash` returned `404`; `gemini-3.7-flash` stalled 20–47s; `llama-3.3-70b-versatile` returned `404` on Groq; valid JSON with inner backticks failed parsing. | Deprecated model defaults, no per-call timeout or unhealthy-model circuit breaker, and naive fence regex before `json.loads`. | Switched defaults to `gemini-3.5-flash-lite` + `qwen/qwen3.8-27b`, added 15s Gemini call timeout, circuit breaker (`_unhealthy_models`), direct-JSON-first parsing, and untrusted tag escaping. Pinned by `test_llm.py`. |
| **QA-05** | `verifier.py` | Real founders from Postman's JSON-LD were dropped as "ungrounded"; confidence hit `1.00` even when founders or clean execution were missing. | `page_blob` omitted `page.json_ld_objects`; `completeness_score` did not distinguish executive/founder presence from non-executive staff; `errors` did not reduce `reliability_score`. | Indexed `json_ld_objects` into `page_blob`; calibrated `completeness_score` (explicit executive/founder + functional email weights) and `reliability_score` (`0.05` error penalty). Pinned by `test_verifier_accepts_leaders_and_provenance_from_json_ld` & `test_verifier_calibrates_confidence_below_one_without_executive_or_when_errors_occur`. |
| **QA-06** | `search.py` & `graph.py` | `supabase.com` missed CEO/CTO when `Tracy Lane (General Counsel)` was found on `/contact-us`; `vapi.ai` returned URL titles, city homonym (`Vapi, Gujarat`), activity likes, and former employee (`Ryan McWhorter`). | Founder discovery only ran when `leadership` was empty; `validate_linkedin_candidate` scanned `## Recent Activity`, `Location:`, and past `## Experience` ranges equally. | Triggered founder discovery whenever no executive/founder role exists; added heading fallback parser (`# Name`), activity/location stripping, non-leader role filter, and current-vs-former employment date parsing. Pinned by `test_search_extracts_name_from_content_heading_and_filters_activity_noise` & `test_search_rejects_former_employee_and_non_leader_and_runs_founder_search_when_only_counsel_found`. |

---

## 2. Remaining Known Limitations
- **Free-Tier API Quotas:** Under heavy multi-domain runs (`5+` sites back-to-back), free-tier Gemini (`20 req/day` on `3.8-flash`) and Groq rate limits can degrade extraction hops to deterministic/search `partial` outputs (`resilience_rate: 1.0`, zero crashes).
- **Sites Without Public `mailto:` Emails:** Domains using JavaScript contact forms instead of `mailto:` links (e.g., `vapi.ai`) correctly return `contact_points: []` rather than fabricating unverified emails.
- **Deferred Minor Polish:** Recorded in final review (strict CLI `--input-file` error on nonexistent path, `parsed.hostname` for `userinfo` URLs, `http(s)` scheme filtering on rendered `<a href>` provenance links).

---

## 3. Release Readiness
- **Lint & Tests:** `ruff check src tests eval` (`0` errors) and `pytest -v` (`45/45` passed).
- **Security & Secret Hygiene:** `.env` and `.cache/` are git-ignored; zero secrets committed in Git history.
- **Verdict:** **Ready for submission** (3-domain live outputs in `output/`, offline replay verified, and generalization benchmark evaluated).
