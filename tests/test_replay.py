import asyncio
from pathlib import Path

from lead_enrichment.cli import run_batch
from lead_enrichment.config import ReplayMode, Settings

FIXTURE_CACHE_DIR = Path(__file__).parent / "fixtures" / "replay"


def test_full_offline_replay_three_mandatory_domains(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        groq_api_key=None,
        tavily_api_key=None,
        enable_search_fallback=True,
        replay_mode=ReplayMode.FULL,
        cache_dir=FIXTURE_CACHE_DIR,
    )
    out_dir = tmp_path / "output"
    report = asyncio.run(
        run_batch(
            domains=["postman.com", "supabase.com", "vapi.ai"],
            settings=settings,
            output_dir=out_dir,
            show_dashboard=False,
        )
    )

    assert report.run_metadata.total_domains == 3
    assert report.run_metadata.failed == 0
    assert report.run_metadata.replay_mode == "full"

    by_domain = {r.domain: r for r in report.results}
    for dom in ("postman.com", "supabase.com", "vapi.ai"):
        item = by_domain[dom]
        assert item.status == "success"
        assert item.company_overview
        assert item.target_audience_icp
        assert len(item.leadership) >= 1
        assert any(m.linkedin_url for m in item.leadership)
        assert item.confidence_score >= 0.65
        assert any(p.verified for p in item.provenance)
        assert item.telemetry.token_savings_pct > 0.0

    assert report.run_metadata.total_llm_attempts == 0
    assert report.run_metadata.total_search_attempts == 0
    assert report.run_metadata.total_llm_cache_hits == 5
    assert report.run_metadata.total_estimated_cost_usd is None
    assert [len(item.leadership) for item in report.results] == [3, 2, 2]
    assert [len(item.contact_points) for item in report.results] == [2, 3, 0]
    assert all(m.verified and m.linkedin_url for r in report.results for m in r.leadership)
    assert all(not r.errors and not r.telemetry.warnings for r in report.results)
    assert (out_dir / "output.json").exists()
    assert (out_dir / "output.csv").exists()
    assert (out_dir / "report.html").exists()
