# Engineering QA & Release Readiness Report

**Project:** Autonomous Lead Enrichment Agent  
**Target Assignment:** SoftwareBrio — AI Engineer Intern Take-Home  
**Test Suite:** `50/50` passing (`pytest -v`), `ruff check src tests eval` clean (`0` errors), GitHub Actions CI green  
**Live Evaluation (3 Mandatory Targets):**
- `weighted_benchmark_score: 0.9389` (`postman.com: 1.0`, `supabase.com: 0.9167`, `vapi.ai: 0.90`)
- `avg_leadership_recall: 1.0`, `avg_leadership_precision: 1.0`, `avg_linkedin_validity: 1.0`, `avg_contact_validity: 0.6667`, `avg_provenance_validity: 1.0`
- `input_to_output_completion_rate: 1.0`, `successful_enrichment_rate: 1.0`, `partial_recovery_rate: 0.0`, `failure_rate: 0.0`, `unhandled_exception_rate: 0.0`

---

## 1. Defects & Security Findings Discovered & Resolved

| ID | Component | Symptom / Risk Observed | Root Cause | Fix & Regression Test |
|---|---|---|---|---|
| **QA-01** | `crawler.py` | Live Playwright navigation timeouts skipped `tenacity` exponential backoff (`retries=0`). | `playwright.async_api.TimeoutError` inherits from `playwright._impl._errors.Error`, not built-in Python `TimeoutError`. | Added `PlaywrightError` to `AsyncRetrying` retryable tuple. Pinned by `test_crawler_retries_playwright_native_timeout_error`. |
| **QA-02** | `verifier.py` & `search.py` | Unverified LLM search-snippet extractions or rejected namesake profiles could be accepted as `verified=True`. | `verifier.py` pre-populated `known_linkedin_urls` from unverified `search_leaders`; `search.py` forwarded unfiltered snippets to `extract_from_search_snippets`. | Removed unverified `search_leaders` pre-population; filtered snippets through `validate_linkedin_candidate` before LLM fallback. Pinned by `test_search_rejects_namesake_even_when_llm_snippet_fallback_runs` & `test_verifier_rejects_unverified_search_leader_not_in_corpus`. |
| **QA-03** | `graph.py` | Mid-graph wall-clock timeout (`DOMAIN_TIMEOUT_S`) discarded already-extracted overview/pages/tokens and returned an empty `failed` record. | `compiled.ainvoke(...)` discarded intermediate state on `asyncio.CancelledError`/`TimeoutError`. | Switched to `compiled.astream(..., stream_mode="values")` updating a `latest_state` snapshot per node, running `verify_and_score` with `budget_exhausted=True` on timeout. Pinned by `test_graph_timeout_mid_run_preserves_partial_state_and_telemetry`. |
| **QA-04** | `llm.py` | `gemini-2.5-flash` returned `404`; `gemini-3.7-flash` stalled 20–47s; `llama-3.3-70b-versatile` returned `404` on Groq; valid JSON with inner backticks failed parsing. | Deprecated model defaults, no per-call timeout or unhealthy-model circuit breaker, and naive fence regex before `json.loads`. | Switched defaults to `gemini-3.5-flash-lite` + `qwen/qwen3.8-27b`, added 15s Gemini call timeout, circuit breaker (`_unhealthy_models`), direct-JSON-first parsing, and untrusted tag escaping. Pinned by `test_llm.py`. |
| **QA-05** | `verifier.py` | Real founders from Postman's JSON-LD were dropped; confidence hit `1.00` without executive coverage; provenance could match unrelated pages or uncorroborated roles. | `page_blob` omitted `json_ld_objects`; `verifier.py` fell back to `all_corpus_texts` on cited `source_url` mismatch and did not verify role text. | Indexed `json_ld_objects`; enforced strict cited-`source_url` provenance matching, role corroboration, executive/functional-contact weights, and `0.05` error penalty. Pinned by `test_verifier.py`. |
| **QA-06** | `search.py` & `graph.py` | `supabase.com` missed CEO/CTO when `Tracy Lane (General Counsel)` was found on `/contact-us`; `vapi.ai` returned URL titles, city homonym (`Vapi, Gujarat`), activity likes, and former employee (`Ryan McWhorter`). | Founder discovery only ran when `leadership` was empty; `validate_linkedin_candidate` scanned `## Recent Activity`, `Location:`, and past `## Experience` ranges equally. | Triggered founder discovery whenever no executive/founder role exists; added heading parser (`# Name`), activity/location stripping, non-leader role filter, and current-vs-former employment date parsing. Pinned by `test_search.py`. |
| **QA-07** | `.github/workflows/ci.yml` | Hosted CI failed on Ruff lint (`exit code 127: ruff: command not found`). | `pip install -e ".[dev]" --no-deps` skipped dev dependencies. | Installed `[dev]` dependencies cleanly (`pip install -e ".[dev]"`). Verified green CI on GitHub Actions. |
| **QA-08** | `eval/benchmark.py` | `resilience_rate` returned `1.0` even if all domains failed; `max(li_validity, contact_validity)` masked missing contacts. | Tautological status-set check and `max()` aggregation across independent criteria. | Replaced with `input_to_output_completion_rate`, `successful_enrichment_rate`, `partial_recovery_rate`, `failure_rate`, `unhandled_exception_rate`, separated `avg_linkedin_validity` & `avg_contact_validity`, and `weighted_benchmark_score`. Pinned by `test_eval.py`. |
| **QA-09** | `config.py` & `crawler.py` | `normalize_domain` misparsed `user:pass@host`; crawler lacked private-network SSRF guards. | Splitting `netloc` on `:` parsed `user` instead of host; no IP/localhost check before Playwright navigation. | Used `parsed.hostname` and added `is_safe_public_hostname` blocking localhost/loopback/RFC1918/link-local targets pre-fetch and post-redirect. Pinned by `test_models_config.py` & `test_crawler.py`. |
| **QA-10** | `exporters.py` | `report.html` allowed non-HTTP(S) `href`s (`javascript:`); CSV cells lacked formula-injection protection. | `html.escape` alone does not filter `javascript:` URLs; raw CSV strings starting with `=`, `+`, `-`, `@` execute in spreadsheets. | Added `_safe_http_url` (`http`/`https` allowlist) and `_csv_safe` prefix quoting. Pinned by `test_exporters_block_javascript_href_and_csv_formula_injection`. |

---

## 2. Remaining Known Limitations
- **Free-Tier API Quotas:** Under multi-domain runs (`5+` sites back-to-back), free-tier Gemini (`20 req/day` on `3.8-flash`) and Groq rate limits can degrade extraction hops to deterministic/search `partial` outputs without crashing (`unhandled_exception_rate: 0.0`).
- **Sites Without Public `mailto:` Emails:** Domains using JavaScript contact forms instead of `mailto:` links (e.g., `vapi.ai`) return `contact_points: []` rather than fabricating unverified emails.
- **Keyword-Based Benchmark Limits:** `eval/benchmark.py` measures weighted keyword recall, leadership precision/recall, person-matched LinkedIn validity, and provenance verification; semantic paraphrases outside `ground_truth.json` keywords can undercount overview/ICP quality.

---

## 3. Release Readiness
- **Lint & Tests:** `ruff check src tests eval` (`0` errors) and `pytest -v` (`50/50` passed).
- **Security & Secret Hygiene:** `.env` and `.cache/` are git-ignored; zero secrets committed in Git history.
- **Verdict:** **Ready for submission**.
