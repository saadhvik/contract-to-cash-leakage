import subprocess
import sys
from pathlib import Path
import polars as pl


def test_cli_generate_end_to_end_small_scenario(tmp_path, monkeypatch):
    # Use a tiny scenario override so the full pipeline runs in seconds, and
    # monkeypatch CUAD loading to avoid network access in CI, mirroring Task 7's test.
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records():
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(10)
        ]
    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)

    from c2c.cli import run_generate
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({
        "root_seed": 1,
        "portfolio": {"master_agreements": 10, "subscriptions_per_master": 2,
                       "business_units": 6, "currencies": ["USD"]},
        "period": {"start": "2023-01-01", "end": "2023-02-28"},
        "revenue": {"total_usd": 1_000_000, "annualized_usd": 1_000_000},
    })
    out_dir = tmp_path / "bronze"
    result = run_generate(cfg, out_dir=out_dir)

    assert (out_dir / "fct_invoice_line").exists()
    assert (out_dir / "gold_leakage_event").exists()
    assert result["tieout_variance_pre_injection"] == 0
    assert result["manifest"]["row_counts"]["fct_invoice_line"] > 0
    assert len(result["ground_truth_events"]) > 0
