from pathlib import Path
import polars as pl
from deltalake import write_deltalake


def write_bronze_tables(tables: dict[str, pl.DataFrame], base_path: Path,
                          partition_by: dict[str, list[str]] | None = None) -> None:
    partition_by = partition_by or {}
    base_path = Path(base_path)
    for name, df in tables.items():
        write_deltalake(
            str(base_path / name), df.to_arrow(), mode="overwrite",
            partition_by=partition_by.get(name), schema_mode="overwrite",
        )
