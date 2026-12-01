import subprocess
import sys
from pathlib import Path
import polars as pl


def test_cli_generate_end_to_end_small_scenario(tmp_path, monkeypatch):
    # Use a tiny scenario override so the full pipeline runs in seconds, and
    # monkeypatch CUAD loading to avoid network access in CI, mirroring Task 7's test.
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records(cache_dir=None):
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

    # Every pattern must actually fire. P03 and P05 previously produced ZERO
    # events in the real pipeline (no SLA_CREDIT lines were ever emitted, and
    # committed_units defaulted to 1e12), which `len(events) > 0` could not see.
    from collections import Counter
    per_pattern = Counter(e.pattern_code.value for e in result["ground_truth_events"])
    for code in ["P01", "P02", "P03", "P04", "P05"]:
        assert per_pattern.get(code, 0) > 0, f"{code} produced no events: {dict(per_pattern)}"

    # Dimension + gold-terms tables are persisted alongside the fact table.
    for table in ["dim_customer", "dim_contract", "contract_terms_gold"]:
        assert (out_dir / table).exists(), f"{table} was not written"


def test_cli_generate_emits_non_usd_lines_with_real_fx(tmp_path, monkeypatch):
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records(cache_dir=None):
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(20)
        ]
    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)

    from c2c.cli import run_generate
    from omegaconf import OmegaConf
    import polars as pl
    from deltalake import DeltaTable

    cfg = OmegaConf.create({
        "root_seed": 3,
        "portfolio": {"master_agreements": 20, "subscriptions_per_master": 2,
                       "business_units": 6, "currencies": ["USD", "EUR", "GBP"]},
        "period": {"start": "2023-01-01", "end": "2023-03-31"},
        "revenue": {"total_usd": 1_000_000, "annualized_usd": 1_000_000},
    })
    out_dir = tmp_path / "bronze"
    run_generate(cfg, out_dir=out_dir)
    lines = pl.from_arrow(DeltaTable(str(out_dir / "fct_invoice_line")).to_pyarrow_table())

    non_usd = lines.filter(pl.col("currency") != "USD")
    assert non_usd.height > 0, "multi-currency portfolio produced only USD lines"
    assert (non_usd["fx_rate_to_usd"] != 1.0).all(), "non-USD lines carry an fx rate of 1.0"


def test_root_seed_changes_generated_output(tmp_path, monkeypatch):
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records(cache_dir=None):
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(10)
        ]
    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)

    from c2c.cli import run_generate
    from omegaconf import OmegaConf

    def _cfg(seed):
        return OmegaConf.create({
            "root_seed": seed,
            "portfolio": {"master_agreements": 10, "subscriptions_per_master": 2,
                           "business_units": 6, "currencies": ["USD"]},
            "period": {"start": "2023-01-01", "end": "2023-02-28"},
            "revenue": {"total_usd": 1_000_000, "annualized_usd": 1_000_000},
        })

    a = run_generate(_cfg(11), out_dir=tmp_path / "a")
    b = run_generate(_cfg(12), out_dir=tmp_path / "b")
    assert (a["manifest"]["table_hashes"]["fct_invoice_line"]
            != b["manifest"]["table_hashes"]["fct_invoice_line"]), \
        "root_seed did not change clean-world output"
