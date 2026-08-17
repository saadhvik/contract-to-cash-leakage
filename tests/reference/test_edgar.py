import polars as pl
from pathlib import Path
from c2c.reference.edgar import fetch_sector_seasonality


def test_seasonality_cache_roundtrip(tmp_path):
    cache_file = tmp_path / "TECH.parquet"
    df = pl.DataFrame({"month": list(range(1, 13)), "seasonality_index": [1.0] * 12})
    df.write_parquet(cache_file)
    result = fetch_sector_seasonality("TECH", cache_dir=tmp_path)
    assert result.height == 12
    assert abs(result["seasonality_index"].mean() - 1.0) < 0.05
