import polars as pl
from omegaconf import OmegaConf
from c2c.manifest import build_manifest, verify_manifest, sha256_of_sorted_dataframe


def test_sha256_is_order_independent_after_sort():
    df1 = pl.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
    df2 = pl.DataFrame({"id": [3, 1, 2], "val": ["c", "a", "b"]})
    assert sha256_of_sorted_dataframe(df1, sort_by=["id"]) == sha256_of_sorted_dataframe(df2, sort_by=["id"])


def test_sha256_differs_on_content_change():
    df1 = pl.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    df2 = pl.DataFrame({"id": [1, 2], "val": ["a", "X"]})
    assert sha256_of_sorted_dataframe(df1, sort_by=["id"]) != sha256_of_sorted_dataframe(df2, sort_by=["id"])


def test_build_and_verify_manifest_roundtrip():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    tables = {"dim_customer": pl.DataFrame({"customer_id": ["C1", "C2"], "name": ["A", "B"]})}
    manifest = build_manifest(tables, cfg, root_seed=42, code_hash="abc123")
    assert "table_hashes" in manifest
    assert manifest["root_seed"] == 42
    mismatches = verify_manifest(manifest, tables)
    assert mismatches == []


def test_verify_manifest_detects_drift():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    tables = {"dim_customer": pl.DataFrame({"customer_id": ["C1", "C2"], "name": ["A", "B"]})}
    manifest = build_manifest(tables, cfg, root_seed=42, code_hash="abc123")
    drifted_tables = {"dim_customer": pl.DataFrame({"customer_id": ["C1", "C2"], "name": ["A", "CHANGED"]})}
    mismatches = verify_manifest(manifest, drifted_tables)
    assert mismatches == ["dim_customer"]
