from decimal import Decimal
import polars as pl
from c2c.validate.tieout import tieout_variance, header_lines_reconcile


def test_tieout_variance_zero_for_consistent_lines():
    lines = pl.DataFrame({
        "invoice_line_id": ["IL-1", "IL-2"],
        "gross_amount": [1000.00, 200.00],
        "discount_pct_applied": [0.0, 0.0],
        "net_amount": [1000.00, 200.00],
    })
    assert tieout_variance(lines) == Decimal("0")


def test_tieout_variance_nonzero_for_bad_line():
    lines = pl.DataFrame({
        "invoice_line_id": ["IL-1"],
        "gross_amount": [1000.00],
        "discount_pct_applied": [0.0],
        "net_amount": [999.00],  # should be 1000.00
    })
    assert tieout_variance(lines) != Decimal("0")


def test_header_lines_reconcile_flags_mismatch():
    headers = pl.DataFrame({"invoice_id": ["INV-1"], "total_amount": [1000.00]})
    lines = pl.DataFrame({"invoice_id": ["INV-1", "INV-1"], "net_amount_usd": [500.00, 400.00]})
    mismatches = header_lines_reconcile(headers, lines)
    assert mismatches.height == 1

def test_header_lines_reconcile_empty_when_matched():
    headers = pl.DataFrame({"invoice_id": ["INV-1"], "total_amount": [900.00]})
    lines = pl.DataFrame({"invoice_id": ["INV-1", "INV-1"], "net_amount_usd": [500.00, 400.00]})
    mismatches = header_lines_reconcile(headers, lines)
    assert mismatches.height == 0
