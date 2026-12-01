from pathlib import Path
from omegaconf import OmegaConf
from c2c.certify import run_certify


def test_run_certify_returns_all_gate_keys(tmp_path, monkeypatch):
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records(cache_dir=None):
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(10)
        ]
    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)

    cfg = OmegaConf.create({
        "root_seed": 7,
        "portfolio": {"master_agreements": 10, "subscriptions_per_master": 2,
                       "business_units": 6, "currencies": ["USD"]},
        "period": {"start": "2023-01-01", "end": "2023-02-28"},
        "revenue": {"total_usd": 1_000_000, "annualized_usd": 1_000_000},
    })
    result = run_certify(cfg, bronze_dir=tmp_path / "bronze")
    for key in ["provenance", "fidelity", "ground_truth_summary", "detectability_ceiling",
                 "separability", "reproducibility", "manifest"]:
        assert key in result
    assert isinstance(result["fidelity"]["G7_benford"]["passed"], bool)
    assert result["reproducibility"]["passed"] is True, result["reproducibility"]
    assert result["reproducibility"]["mismatched_tables"] == []
