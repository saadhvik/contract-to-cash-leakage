from pathlib import Path
import polars as pl
import pytest
from omegaconf import OmegaConf
from c2c.generate.portfolio import (
    CUAD_CACHE_FILENAME, _load_cuad_records, build_portfolio, extract_cuad_party_names,
)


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


def test_extract_cuad_party_names_keeps_fixed_two_per_record_stride():
    # The middle record has no "between X and Y" text. If the fallback appended
    # only one name, record 2's name would shift into record 1's slot and every
    # subsequent customer would be mis-attributed to the wrong contract.
    fixture = [
        {"title": "First_Agreement", "context": "between Alpha Corp and Beta LLC."},
        {"title": "No_Parties_Here", "context": "This document has no party clause."},
        {"title": "Third_Agreement", "context": "between Gamma Inc and Delta Ltd."},
    ]
    names = extract_cuad_party_names(fixture)
    assert len(names) == 2 * len(fixture)
    assert names[0] == "Alpha Corp"
    assert names[2] == "No Parties Here"
    assert names[4] == "Gamma Inc", "stride broken: later records shifted"


def test_load_cuad_records_uses_cache_without_network(tmp_path, monkeypatch):
    # Mirrors the FRED cache test: a populated cache must satisfy the call with
    # no dataset download at all.
    cached = pl.DataFrame([{"title": "Cached_Agreement", "context": "between A Corp and B LLC."}])
    cached.write_parquet(tmp_path / CUAD_CACHE_FILENAME)

    import datasets
    def _boom(*a, **k):
        raise AssertionError("network hit despite a populated CUAD cache")
    monkeypatch.setattr(datasets, "load_dataset", _boom)

    records = _load_cuad_records(tmp_path)
    assert records == [{"title": "Cached_Agreement", "context": "between A Corp and B LLC."}]


def test_load_cuad_records_writes_cache_on_first_load(tmp_path, monkeypatch):
    import datasets
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: [
        {"title": "T1", "context": "between A and B."},
        {"title": "T1", "context": "duplicate title, dropped"},
        {"title": "T2", "context": "between C and D."},
    ])
    records = _load_cuad_records(tmp_path)
    assert [r["title"] for r in records] == ["T1", "T2"]
    assert (tmp_path / CUAD_CACHE_FILENAME).exists()


def test_build_portfolio_shape(tmp_path, monkeypatch):
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    # Monkeypatch the CUAD loader to a tiny deterministic fixture for speed/no-network.
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records(cache_dir=None):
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
