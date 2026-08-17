from pathlib import Path
import polars as pl
from fredapi import Fred
from c2c.config import get_credential


def fetch_fred_series(series_id: str, cache_dir: Path = Path("data/reference")) -> pl.DataFrame:
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"{series_id}.parquet"
    if cache_file.exists():
        return pl.read_parquet(cache_file)

    api_key = get_credential("FRED_API_KEY")
    fred = Fred(api_key=api_key)
    series = fred.get_series(series_id)
    df = pl.DataFrame(
        {"date": [d.strftime("%Y-%m-%d") for d in series.index], "value": series.values}
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_file)
    return df
