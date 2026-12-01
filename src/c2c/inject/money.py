"""Helpers keeping injected invoice lines arithmetically coherent.

Injectors must not mutate ``net_amount_usd`` alone: because ``fx_rate_to_usd``
is 1.0 for USD lines, ``abs(net_amount_usd - net_amount)`` would then be exactly
0 for every clean row and nonzero for every injected row -- a perfect label leak.
Every injector recomputes the whole money chain instead, preserving the same
invariant ``FctInvoiceLine.net_matches_discount_arithmetic`` enforces:

    net_amount     == round(gross_amount * (1 - discount_pct_applied), 2)
    net_amount_usd == round(net_amount * fx_rate_to_usd, 2)
"""
from __future__ import annotations
import polars as pl


def column_or_default(df: pl.DataFrame, name: str, default: float) -> list[float]:
    """Return ``name`` as a python list, or a constant list if absent."""
    if name in df.columns:
        return [default if v is None else float(v) for v in df[name].to_list()]
    return [default] * df.height


def recompute(gross: float, discount_pct: float, fx_rate: float) -> tuple[float, float, float]:
    """Return (gross, net, net_usd) rounded the way the rating engine rounds."""
    g = round(gross, 2)
    net = round(g * (1.0 - discount_pct), 2)
    net_usd = round(net * fx_rate, 2)
    return g, net, net_usd
