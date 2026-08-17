from pathlib import Path
import polars as pl


def fetch_sector_seasonality(sector_code: str, cache_dir: Path = Path("data/reference")) -> pl.DataFrame:
    """Returns a 12-row monthly seasonality index for the given sector,
    derived from SEC EDGAR XBRL quarterly Revenues facts aggregated by
    sector and interpolated to monthly. Reads from cache; population of
    the cache from the live EDGAR API is a documented manual step
    (data/reference/README.md) run once per sector, since EDGAR's bulk
    XBRL frames endpoint requires no API key but a slow paginated pull."""
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"{sector_code}.parquet"
    if not cache_file.exists():
        raise FileNotFoundError(
            f"No cached seasonality data for sector {sector_code!r} at {cache_file}. "
            "Run scripts/fetch_edgar_seasonality.py once to populate data/reference/, "
            "or supply the parquet file manually per data/reference/README.md."
        )
    return pl.read_parquet(cache_file)
