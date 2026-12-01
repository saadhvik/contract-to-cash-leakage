from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.inject.money import column_or_default, recompute
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class DiscountInjector(LeakageInjector):
    code = "P02"
    target_rate = 0.024
    systematic_share = 0.78

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        no_approval = df["approval_ref"].is_null() if "approval_ref" in df.columns else pl.Series([True] * df.height)
        return (df["line_type"] == "BASE") & no_approval

    def apply(self, df, idx, rng):
        # Unapproved excess discount: discount_pct_applied moves, gross is
        # untouched, and net/net_usd are rederived from the new discount.
        gross = column_or_default(df, "gross_amount", 0.0)
        disc = column_or_default(df, "discount_pct_applied", 0.0)
        fx = column_or_default(df, "fx_rate_to_usd", 1.0)
        net = column_or_default(df, "net_amount", 0.0)
        net_usd = column_or_default(df, "net_amount_usd", 0.0)
        events = []
        clustered_reps = {"REP-0", "REP-1", "REP-2"}
        for i in idx:
            pre = net_usd[i]
            excess_pts = float(rng.uniform(0.02, 0.11))
            disc[i] = min(1.0, disc[i] + excess_pts)
            gross[i], net[i], net_usd[i] = recompute(gross[i], disc[i], fx[i])
            rep = df["sales_rep_id"][i] if "sales_rep_id" in df.columns else None
            is_sys = rep in clustered_reps
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P02-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P02_DISCOUNT,
                leakage_amount_usd=Decimal(str(round(net_usd[i] - pre, 2))),
                is_systematic=is_sys, systematic_cohort=rep if is_sys else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P02", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(net_usd[i], 2))),
            ))
        return df.with_columns([
            pl.Series("gross_amount", gross),
            pl.Series("discount_pct_applied", disc),
            pl.Series("net_amount", net),
            pl.Series("net_amount_usd", net_usd),
        ]), events
