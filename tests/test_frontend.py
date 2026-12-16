import concurrent.futures
import time

from lead_enrichment.config import Settings
from lead_enrichment.frontend_helpers import (
    check_live_rate_limit,
    execute_enrichment_session,
    parse_combined_inputs,
    parse_uploaded_domains,
    verify_live_access_token,
)


def test_parse_combined_inputs_validates_dedups_and_blocks_ssrf() -> None:
    text = "\n".join(
        [
            "https://www.Postman.com/pricing",
            "postman.com",
            "supabase.com",
            "localhost",
            "169.254.169.254",
            "file:///etc/passwd",
            "notadomain",
        ]
    )
    summary = parse_combined_inputs(text)
    assert summary.valid_domains == ["postman.com", "supabase.com"]
    assert summary.duplicates == ["postman.com"]
    assert "localhost" in summary.blocked_entries
    assert "169.254.169.254" in summary.blocked_entries
    assert "file:///etc/passwd" in summary.invalid_entries
    assert "notadomain" in summary.invalid_entries


def test_parse_uploaded_domains_handles_csv_txt_and_malformed_files() -> None:
    csv_ok = b"company,domain\nVapi,vapi.ai\nPostman,postman.com\n"
    tokens, warnings = parse_uploaded_domains("leads.csv", csv_ok)
    assert tokens == ["vapi.ai", "postman.com"]
    assert warnings == []

    tokens_bin, warn_bin = parse_uploaded_domains("bad.csv", b"\x00\x01\x02")
    assert tokens_bin == []
    assert any("binary" in w.lower() for w in warn_bin)

    tokens_bad_utf8, warn_utf8 = parse_uploaded_domains("bad.txt", b"\xff\xfe\xfd")
    assert tokens_bad_utf8 == []
    assert any("utf-8" in w.lower() for w in warn_utf8)

    tokens_ext, warn_ext = parse_uploaded_domains("payload.exe", b"postman.com")
    assert tokens_ext == []
    assert any("unsupported" in w.lower() for w in warn_ext)

    tokens_empty, warn_empty = parse_uploaded_domains("empty.csv", b"")
    assert tokens_empty == []
    assert any("empty" in w.lower() for w in warn_empty)


def test_live_access_gate_and_rate_limits() -> None:
    no_key_settings = Settings(_env_file=None, app_live_access_key=None, gemini_api_key="g")
    ok, msg = verify_live_access_token("anything", no_key_settings)
    assert ok is False
    assert "restricted" in msg.lower()

    locked_settings = Settings(
        _env_file=None,
        app_live_access_key="demo-secret-key",
        gemini_api_key="AIzaDummyKey1234567890",
    )
    ok_bad, _ = verify_live_access_token("wrong", locked_settings)
    ok_good, _ = verify_live_access_token("demo-secret-key", locked_settings)
    assert ok_bad is False
    assert ok_good is True

    now = time.monotonic()
    allowed_cool, cool_msg = check_live_rate_limit(
        last_live_ts=now - 3.0,
        live_runs_in_session=1,
        now_ts=now,
        cooldown_s=15.0,
    )
    assert allowed_cool is False
    assert "wait" in (cool_msg or "").lower()

    allowed_cap, cap_msg = check_live_rate_limit(
        last_live_ts=now - 30.0,
        live_runs_in_session=5,
        now_ts=now,
        cooldown_s=15.0,
    )
    assert allowed_cap is False
    assert "session limit" in (cap_msg or "").lower()


def test_execute_enrichment_session_replay_and_concurrent_isolation() -> None:
    def _run_one(domains: list[str]) -> tuple[str, list[str], list[str]]:
        bundle = execute_enrichment_session(
            domains=domains,
            live_mode=False,
            max_pages_per_domain=6,
            max_search_calls=4,
            max_concurrency=2,
            domain_timeout_s=30.0,
            enable_search_fallback=True,
            base_settings=Settings(_env_file=None),
        )
        return (
            bundle.mode,
            [r.domain for r in bundle.report.results],
            [e.node for e in bundle.events],
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_one, ["postman.com"])
        f2 = pool.submit(_run_one, ["supabase.com", "vapi.ai"])
        m1, d1, e1 = f1.result()
        m2, d2, e2 = f2.result()

    assert m1 == "demo_replay"
    assert m2 == "demo_replay"
    assert d1 == ["postman.com"]
    assert d2 == ["supabase.com", "vapi.ai"]
    assert "crawl_home" in e1 and "verify_and_score" in e1
    assert "crawl_home" in e2 and "complete" in e2


def test_streamlit_app_smoke_demo_replay_execution() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # Default text area has the 3 mandatory domains; trigger Public Demo button.
    demo_btn = next(b for b in at.button if "Run Public Demo" in b.label)
    demo_btn.click().run(timeout=20)
    assert not at.exception
    assert len(at.tabs) == 4
