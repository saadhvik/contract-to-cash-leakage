from decimal import Decimal, ROUND_HALF_EVEN
import polars as pl

_Q = Decimal("0.01")


def tieout_variance(invoice_lines: pl.DataFrame) -> Decimal:
    total = Decimal("0")
    for row in invoice_lines.iter_rows(named=True):
        gross = Decimal(str(row["gross_amount"]))
        disc = Decimal(str(row["discount_pct_applied"]))
        expected = (gross * (Decimal("1") - disc)).quantize(_Q, rounding=ROUND_HALF_EVEN)
        actual = Decimal(str(row["net_amount"])).quantize(_Q, rounding=ROUND_HALF_EVEN)
        total += abs(expected - actual)
    return total.quantize(_Q, rounding=ROUND_HALF_EVEN)


def header_lines_reconcile(headers: pl.DataFrame, lines: pl.DataFrame) -> pl.DataFrame:
    agg = lines.group_by("invoice_id").agg(pl.col("net_amount_usd").sum().alias("lines_total"))
    joined = headers.join(agg, on="invoice_id", how="left").with_columns(
        (pl.col("total_amount") - pl.col("lines_total")).abs().alias("variance")
    )
    return joined.filter(pl.col("variance") > 0.01)
