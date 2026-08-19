from __future__ import annotations
from dataclasses import dataclass
import polars as pl


@dataclass
class JoinCheckResult:
    orphan_count: int
    ok: bool
    detail: pl.DataFrame | None = None


def check_join(left: pl.DataFrame, right: pl.DataFrame, left_key: str, right_key: str,
                cardinality: str = "N:1") -> JoinCheckResult:
    right_keys = set(right[right_key].to_list())
    orphans = left.filter(~pl.col(left_key).is_in(right_keys))
    return JoinCheckResult(orphan_count=orphans.height, ok=orphans.height == 0, detail=orphans)


def check_asof_join_single_match(
    lines: pl.DataFrame, terms: pl.DataFrame, line_date_col: str,
    term_valid_from_col: str, term_valid_to_col: str, key_col: str,
) -> JoinCheckResult:
    bad_rows = []
    for line in lines.iter_rows(named=True):
        line_date = line[line_date_col]
        key_val = line[key_col]
        candidates = terms.filter(
            (pl.col(key_col) == key_val)
            & (pl.col(term_valid_from_col) <= line_date)
            & (pl.col(term_valid_to_col).is_null() | (pl.col(term_valid_to_col) >= line_date))
        )
        if candidates.height != 1:
            bad_rows.append({**line, "match_count": candidates.height})
    detail = pl.DataFrame(bad_rows) if bad_rows else None
    return JoinCheckResult(orphan_count=len(bad_rows), ok=len(bad_rows) == 0, detail=detail)
