from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
import polars as pl
from omegaconf import DictConfig, OmegaConf


def sha256_of_sorted_dataframe(df: pl.DataFrame, sort_by: list[str]) -> str:
    sorted_df = df.sort(sort_by)
    payload = sorted_df.write_json()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_manifest(tables: dict[str, pl.DataFrame], scenario_cfg: DictConfig,
                    root_seed: int, code_hash: str) -> dict:
    table_hashes = {}
    row_counts = {}
    for name, df in tables.items():
        sort_key = df.columns[0]
        table_hashes[name] = sha256_of_sorted_dataframe(df, sort_by=[sort_key])
        row_counts[name] = df.height

    return {
        "root_seed": root_seed,
        "scenario_hash": hashlib.sha256(OmegaConf.to_yaml(scenario_cfg).encode()).hexdigest(),
        "code_hash": code_hash,
        "table_hashes": table_hashes,
        "row_counts": row_counts,
        "generated_at_utc": "STATIC_FOR_TEST",  # real pipeline stamps at write time (Task 16 CLI), not here
    }


def verify_manifest(manifest: dict, tables: dict[str, pl.DataFrame]) -> list[str]:
    mismatches = []
    for name, expected_hash in manifest["table_hashes"].items():
        if name not in tables:
            mismatches.append(name)
            continue
        sort_key = tables[name].columns[0]
        actual_hash = sha256_of_sorted_dataframe(tables[name], sort_by=[sort_key])
        if actual_hash != expected_hash:
            mismatches.append(name)
    return mismatches
