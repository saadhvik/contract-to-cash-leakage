import polars as pl
from omegaconf import OmegaConf
from c2c.generate.legitimate import apply_legitimate_deviations


def _sample_lines(n=10_000):
    return pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(n)],
        "line_type": ["BASE"] * n,
        "gross_amount": [1000.0] * n,
        "net_amount": [1000.0] * n,
        "approval_ref": [None] * n,
        "amendment_id": [None] * n,
        "case_id": [None] * n,
    })


def test_apply_legitimate_deviations_rates_within_tolerance():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    lines = apply_legitimate_deviations(_sample_lines(), cfg)
    n = lines.height
    proration_rate = lines.filter(pl.col("deviation_type") == "PRORATION").height / n
    assert 0.04 <= proration_rate <= 0.08  # target 6%, tolerance for sampling noise


def test_justification_keys_populated_for_flagged_deviations():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    lines = apply_legitimate_deviations(_sample_lines(), cfg)
    discount_rows = lines.filter(pl.col("deviation_type") == "APPROVED_OFF_TIER_DISCOUNT")
    assert discount_rows.height > 0
    assert discount_rows["approval_ref"].null_count() == 0
