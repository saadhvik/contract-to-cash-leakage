import polars as pl
from c2c.validate.gx_suites import check_join, check_asof_join_single_match


def test_check_join_zero_orphans_passes():
    left = pl.DataFrame({"contract_id": ["C1", "C2"], "customer_id": ["CU1", "CU2"]})
    right = pl.DataFrame({"customer_id": ["CU1", "CU2"]})
    result = check_join(left, right, left_key="customer_id", right_key="customer_id")
    assert result.ok
    assert result.orphan_count == 0


def test_check_join_detects_orphans():
    left = pl.DataFrame({"contract_id": ["C1", "C2"], "customer_id": ["CU1", "CU_MISSING"]})
    right = pl.DataFrame({"customer_id": ["CU1"]})
    result = check_join(left, right, left_key="customer_id", right_key="customer_id")
    assert not result.ok
    assert result.orphan_count == 1


def test_check_asof_join_single_match_detects_overlap_fanout():
    lines = pl.DataFrame({"invoice_line_id": ["IL-1"], "contract_id": ["C1"],
                            "billing_period_start": ["2023-06-01"]})
    # Two overlapping valid_from/valid_to ranges for the same contract -> fan-out
    terms = pl.DataFrame({
        "contract_id": ["C1", "C1"],
        "valid_from": ["2023-01-01", "2023-05-01"],
        "valid_to": [None, None],
    })
    result = check_asof_join_single_match(
        lines, terms, line_date_col="billing_period_start",
        term_valid_from_col="valid_from", term_valid_to_col="valid_to", key_col="contract_id",
    )
    assert not result.ok


def test_check_asof_join_single_match_passes_for_clean_scd2():
    lines = pl.DataFrame({"invoice_line_id": ["IL-1"], "contract_id": ["C1"],
                            "billing_period_start": ["2023-06-01"]})
    terms = pl.DataFrame({
        "contract_id": ["C1", "C1"],
        "valid_from": ["2023-01-01", "2023-05-01"],
        "valid_to": ["2023-04-30", None],
    })
    result = check_asof_join_single_match(
        lines, terms, line_date_col="billing_period_start",
        term_valid_from_col="valid_from", term_valid_to_col="valid_to", key_col="contract_id",
    )
    assert result.ok
