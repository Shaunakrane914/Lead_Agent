# Engineering QA & Release Readiness Report

**Project:** Autonomous Lead Enrichment Engine  
**Target Assignment:** SoftwareBrio — AI Engineer Intern Practical Take-Home  
## Verification on 18 December 2026

The local suite passed all 94 cases, including 31 new regression cases, a Chromium test with delayed JavaScript, and the Streamlit app test. Ruff passed. Docker Desktop's Linux engine was unavailable locally. Check the [GitHub Actions run for this revision](https://github.com/Shaunakrane914/Lead_Agent/actions/workflows/ci.yml) for the Linux container build, non-root user, CLI replay and Streamlit health checks.

| Evaluation | Completion | Weighted score | Leader precision | Leader recall | LinkedIn identity |
|---|---:|---:|---:|---:|---:|
| Previous saved sample scored by updated evaluator | 3/3 | 84.58% | 83.33% | 83.33% | 83.33% |
| Final live run | 3/3 | 81.25% | 100% | 100% | 100% |
| Curated offline examples | 3/3 | 89.58% | 100% | 100% | 100% |

The new evaluator requires complete reference names and counts every term in each keyword list. The earlier 93.89% score used a different formula. Under the revised rules, the fresh summaries covered fewer overview and audience keywords than the saved sample. Identity coverage increased. The benchmark is a regression aid and cannot establish independent factual accuracy.

The [live report](../output/output.json) contains seven verified leaders, seven LinkedIn profiles and seven addresses. Vapi had no verified email. Its abbreviated profile was resolved using a first-party event listing. Six successful model calls and six search requests took 86.97 seconds of batch time, with $0.00458 in estimated model usage and no provider failures. Replaying those exact captures reproduced the live benchmark without provider requests.

### Regression checks added in this review

| Failure | Correction | Test or evidence |
|---|---|---|
| A dropped CEO reappeared through empty search results | Search receives grounded leaders and the final merge checks the profile evidence independently | `test_hallucinated_ceo_cannot_return_through_empty_search` |
| A company mentioned as a tool counted as an employer | Require an explicit role tied to the company and exclude activity and past positions | `test_tool_users_and_former_employees_are_not_company_leaders` |
| An abbreviated surname earned full benchmark credit | Match full names and seek separate company evidence for abbreviated profiles | `test_name_resolution_needs_independent_evidence` |
| A second extraction discarded better evidence | Preserve each earlier grounded value and citation when its replacement is unsupported | `test_retain_only_supported_fields_on_second_pass` |
| Deeper links and pagination were lost | Expand the queue after every page, normalize pagination and enforce depth and count limits | `test_nested_navigation_and_pagination_are_bounded` |
| Deduplication removed valid address-only pages | Keep source-specific metadata even when prose is removed. Match complete mailbox tokens for labels | `test_empty_and_duplicate_prose_keep_signal_sources` |
| Empty or malformed model responses passed validation | Use a required JSON Schema, local semantic validation and bounded retries | `test_provider_contract_rejects_semantic_and_schema_errors` |
| Failed attempts and cache hits distorted cost reporting | Track each attempt per domain, including rejected responses with known usage | `test_attempts_include_invalid_and_failed_responses`, `test_full_offline_replay_three_mandatory_domains` |

Reproduce locally with `python -m pytest -q`, `ruff check src tests eval app.py` and the commands in the [README](../README.md#evaluation). The recorded [evaluation](../output/evaluation.json) uses all three expected domains. CI fails on missing or unsuccessful results.

## 1. Defects## 1. Defects & Security Findings Discovered & Resolved

| ID | Component | Symptom / Risk Observed | Root Cause | Fix & Regression Test |
|---|---|---|---|---|
| **QA-01** | `crawler.py` | Live Playwright timeouts skipped `tenacity` backoff (`retries=0`). | `playwright.async_api.TimeoutError` inherits from `playwright._impl._errors.Error`, not built-in `TimeoutError`. | Added `PlaywrightError` to `AsyncRetrying` retryable tuple. Test: `test_crawler_retries_playwright_native_timeout_error`. |
| **QA-02** | `verifier.py` & `search.py` | Namesake or unverified search-snippet leaders could pass verification. | Pre-populated LinkedIn URLs from unverified search output; passed unfiltered snippets to LLM fallback. | Filtered snippets through `validate_linkedin_candidate` prior to LLM fallback and removed unverified pre-population. Tests: `test_search_rejects_namesake_even_when_llm_snippet_fallback_runs`, `test_verifier_rejects_unverified_search_leader_not_in_corpus`. |
| **QA-03** | `graph.py` | Wall-clock domain timeout discarded extracted overview/telemetry. | `ainvoke` discarded partial state on cancellation. | Switched to `astream(..., stream_mode="values")` preserving `latest_state` into `verify_and_score`. Test: `test_graph_timeout_mid_run_preserves_partial_state_and_telemetry`. |
| **QA-04** | `llm.py` | Deprecated Gemini defaults caused `404`; naive JSON fence splitting broke valid backtick excerpts. | Hardcoded stale model and pre-parse regex stripping. | Switched defaults (`gemini-3.5-flash-lite` -> `3.7`/`3.8` -> Groq `qwen/qwen3.8-27b`), added direct-JSON parsing + tag escaping. Tests: `test_llm.py`. |
| **QA-05** | `verifier.py` | Valid JSON-LD founders dropped; confidence hit `1.00` without executive coverage; off-page provenance accepted. | Omitted `json_ld_objects`, lacked source-URL strictness and executive/functional-contact weights. | Indexed JSON-LD, enforced cited `source_url` provenance matching, and calibrated weights. Tests: `test_verifier.py`. |
| **QA-06** | `search.py` & `graph.py` | `supabase.com` stopped searching after finding General Counsel; `vapi.ai` picked up city homonyms and former employees. | Founder search only ran when `leadership == []`; LinkedIn check lacked activity/location/date parsing. | Triggered founder search whenever no executive exists; stripped `Location:` & `## Recent Activity`; parsed past `## Experience` ranges. Tests: `test_search.py`. |
| **QA-07** | `.github/workflows/ci.yml` | Hosted CI failed (`ruff: command not found`). | `pip install -e ".[dev]" --no-deps` skipped dev tools. | Installed `pip install -e ".[dev]"` cleanly. |
| **QA-08** | `eval/benchmark.py` | Tautological `resilience_rate` returned `100%` even if all domains failed; `max(li, contact)` hid missing contacts. | Checked allowed enum set and took `max()` across orthogonal criteria. | Replaced with independent completion/success/partial/failure/exception rates and separated LinkedIn vs. contact validity. Tests: `test_eval.py`. |
| **QA-09** | `config.py` & `crawler.py` | URLs with credentials misparsed; lacked private IP checks. | Naive netloc splitting and no IP filter. | Used `parsed.hostname` + `is_safe_public_hostname`. |
| **QA-10** | `exporters.py` | Unsanitized `href` schemes (`javascript:`) and CSV formula cells (`=`, `+`, `-`, `@`). | Missing URL scheme allowlist and CSV neutralization. | Added `_safe_http_url` and `_csv_safe`. Test: `test_exporters_block_javascript_href_and_csv_formula_injection`. |
| **QA-11** | `verifier.py` | Dead `if False` branch existed; leadership verification matched name and role anywhere on a page independently. | Flat whole-page blob check without co-occurrence or proximity window. | Removed dead branch; added `_name_and_role_associated` requiring block/window co-occurrence (`±180–200` chars) or linked JSON-LD Person entity on cited `source_url`. Test: `test_verifier_requires_name_and_role_cooccurrence_in_evidence`. |
| **QA-12** | `eval/benchmark.py` | LinkedIn check matched `"linkedin.com/in/"` substring only; completion rate counted duplicate output rows. | No handle/identity match beyond person name list; used `len(results)`. | Added `validate_linkedin_identity` (scheme/host/`/in/<handle>` + handle/evidence match) and deduplicated unique requested domains. Test: `test_linkedin_identity_validation_beyond_url_pattern_and_unique_completion`. |
| **QA-13** | `security.py`, `crawler.py`, `llm.py`, `search.py` | Hostname SSRF guard checked literal IPs only (bypassable via DNS rebinding, IPv6 ULA/mapped IPs, subrequests, `file://`); raw Google quota JSON & keys could appear in errors. | Missing `getaddrinfo`, Playwright subrequest route inspection, `server_addr()` check, and error scrubbing. | Added `security.py` covering DNS resolution, IPv4/IPv6/CGNAT/mapped-IP checks, Playwright `route` interception, `server_addr()` DNS-rebinding guard, and `sanitize_error_message`. Tests: `tests/test_security.py`. |
| **QA-14** | `llm.py` & `security.py` | During sequential live 3-domain verification, a transient Groq `TimeoutError` on `supabase.com` collapsed to `"Unknown error"` and permanently added `groq` to `_unhealthy_models`, causing `vapi.ai` to fail LLM extraction (`partial`). | `sanitize_error_message` discarded empty-string exception class names; `_unhealthy_models` blacklisted `TimeoutError` permanently while `429` Gemini models stayed active. | Preserved exception class names when `str(exc)` is empty; excluded `TimeoutError` from permanent `_unhealthy_models` blacklisting. Re-running live 3 domains raised success from `2/3` to `3/3` (`100%`). Test: `test_llm_transient_timeout_does_not_blacklist_fallback_provider`. |
| **QA-15** | `app.py` | Headless Playwright check on mobile (`390x844`) failed because `initial_sidebar_state="expanded"` blocked main controls; desktop header had slight top clipping; unescaped excerpts in `unsafe_allow_html` posed XSS risk. | Fixed sidebar state, tight top padding (`1.4rem`), and unescaped scraped strings in HTML blocks. | Set `initial_sidebar_state="auto"`, `padding-top: 3.2rem`, HTML-escaped rendered fields via `html.escape`, and re-verified desktop + mobile Playwright flows cleanly. Tests: `tests/test_frontend.py`. |

---

## 2. Failure-Scenario Verification Matrix

| Scenario | Enforcement Mechanism | Verification Evidence |
|---|---|---|
| **Invalid domains** | `normalize_domain` + `validate_raw_domain_tokens` | `test_parse_combined_inputs_validates_dedups_and_blocks_ssrf`, `test_normalize_domain_rejects_unsafe_schemes` |
| **Unsafe network targets (SSRF)** | `validate_public_url` (IPv4/IPv6/CGNAT/DNS) + Playwright `route` + `server_addr()` | `tests/test_security.py` (`5` tests) & `test_crawler_blocks_private_network_ssrf_targets` |
| **Missing API keys** | Public Demo runs `ReplayMode.FULL`; Live Mode stays disabled if `APP_LIVE_ACCESS_KEY` or keys absent | `test_live_access_gate_and_rate_limits`, `test_full_offline_replay_three_mandatory_domains` |
| **Provider rate limits (`429` / `503`)** | Gemini model rotation -> Groq fallback -> deterministic recovery; error scrubbing | `test_llm_falls_back_from_gemini_to_groq_keeps_none_tokens_and_replays_cache`, `test_llm_transient_timeout_does_not_blacklist_fallback_provider`, mocked quota and recovery tests |
| **Browser timeouts** | `tenacity` backoff on `PlaywrightError`/`TimeoutError`; `astream` partial-state preservation | `test_crawler_retries_playwright_native_timeout_error`, `test_graph_timeout_mid_run_preserves_partial_state_and_telemetry` |
| **Partial extraction** | Blocked/timeout domains fall back to Tavily/DDG search & mailto emails (`partial` status) | `test_graph_blocked_homepage_routes_to_search_fallback_partial`, `test_verifier_recovers_deterministic_emails_when_llm_fails` |
| **Incorrect provenance / role** | Cited `source_url` required + block/window name-role co-occurrence | `test_verifier_enforces_source_specific_provenance_and_role_corroboration`, `test_verifier_requires_name_and_role_cooccurrence_in_evidence` |
| **Concurrent users** | `st.session_state` isolation + per-run `tempfile.TemporaryDirectory` | `test_execute_enrichment_session_replay_and_concurrent_isolation` |
| **Malformed uploaded files** | Size limit, binary null-byte detection, UTF-8 decoding, `.csv`/`.txt` allowlist, missing-column skip | `test_parse_uploaded_domains_handles_csv_txt_and_malformed_files` |

---

## 3. Remaining limitations

The live sample covers three sites on one date. JavaScript controls that do not expose links, changing page structures, provider quotas and incomplete search evidence can change future results. Review the cited source before relying on a contact or role. The QA suite exercises rate limits with mocks because the last live pass had no quota errors.
