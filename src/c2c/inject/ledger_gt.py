from pathlib import Path
import polars as pl
from c2c.contracts.models import GoldLeakageEvent


def write_ground_truth_register(events: list[GoldLeakageEvent], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [e.model_dump(mode="json") for e in events]
    pl.DataFrame(rows).write_parquet(path)
