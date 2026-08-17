from pathlib import Path
from omegaconf import OmegaConf
from c2c.generate.portfolio import build_portfolio, extract_cuad_party_names


def test_extract_cuad_party_names_returns_real_names(tmp_path):
    # Uses a small local fixture standing in for the CUAD dataset shape,
    # so this test needs no network access.
    fixture = [
        {"title": "Acme-Corp_Supply-Agreement", "context": "This Agreement is between Acme Corp and Beta LLC."},
        {"title": "Globex_Services-Agreement", "context": "between Globex Inc. and Delta Partners"},
    ]
    names = extract_cuad_party_names(fixture)
    assert len(names) >= 2
    assert all(isinstance(n, str) and len(n) > 0 for n in names)


def test_build_portfolio_shape(tmp_path, monkeypatch):
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    # Monkeypatch the CUAD loader to a tiny deterministic fixture for speed/no-network.
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records():
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(510)
        ]

    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)
    result = build_portfolio(cfg, cache_dir=tmp_path)
    assert len(result.contracts) == 510
    assert len(result.customers) == 510
    assert len(result.business_units) == 6
    # ~8.2 subscriptions per master -> total in a tight band around 4,182
    assert 3_800 <= result.subscriptions.height <= 4_600
    # provenance: every contract's cuad_source_file is set and non-empty
    assert all(c.cuad_source_file for c in result.contracts)
