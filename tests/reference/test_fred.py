import polars as pl
import pytest
from pathlib import Path
from c2c.reference.fred import fetch_fred_series
from c2c.config import MissingCredentialError


def test_fetch_fred_series_missing_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError):
        fetch_fred_series("CPIAUCSL", cache_dir=tmp_path)


def test_fetch_fred_series_uses_cache_when_present(monkeypatch, tmp_path):
    # No network needed: pre-populate the cache and confirm no API call path is hit.
    monkeypatch.setenv("FRED_API_KEY", "unused-because-cached")
    cache_file = tmp_path / "CPIAUCSL.parquet"
    df = pl.DataFrame({"date": ["2023-01-01", "2023-02-01"], "value": [300.1, 300.8]})
    df.write_parquet(cache_file)
    result = fetch_fred_series("CPIAUCSL", cache_dir=tmp_path)
    assert result.height == 2
    assert set(result.columns) == {"date", "value"}
