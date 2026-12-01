from decimal import Decimal
import numpy as np
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.inject.money import column_or_default, recompute
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class EscalationInjector(LeakageInjector):
    code = "P01"
    target_rate = 0.032
    systematic_share = 0.65

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["line_type"] == "BASE"

    def apply(self, df, idx, rng):
        # The escalation clause was never applied, so the *rate* is understated;
        # gross/net/net_usd are all rederived from it (see inject/money.py).
        rate = column_or_default(df, "applied_unit_rate", 0.0)
        gross = column_or_default(df, "gross_amount", 0.0)
        disc = column_or_default(df, "discount_pct_applied", 0.0)
        fx = column_or_default(df, "fx_rate_to_usd", 1.0)
        net = column_or_default(df, "net_amount", 0.0)
        net_usd = column_or_default(df, "net_amount_usd", 0.0)

        events = []
        n_systematic = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_systematic])
        for i in idx:
            pre = net_usd[i]
            holdback_pct = float(rng.uniform(0.02, 0.06))
            rate[i] = rate[i] * (1.0 - holdback_pct)
            new_gross = gross[i] * (1.0 - holdback_pct)
            gross[i], net[i], net_usd[i] = recompute(new_gross, disc[i], fx[i])
            delta = pre - net_usd[i]
            tier = DetectabilityTier.T1_DETERMINISTIC if i in systematic_idx else DetectabilityTier.T2_STATISTICAL
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P01-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P01_ESCALATION,
                leakage_amount_usd=Decimal(str(round(-delta, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="BU_NORTHEAST" if i in systematic_idx else None,
                detectability_tier=tier, injection_run_id="RUN-P01",
                pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(net_usd[i], 2))),
            ))
        return df.with_columns([
            pl.Series("applied_unit_rate", rate),
            pl.Series("gross_amount", gross),
            pl.Series("net_amount", net),
            pl.Series("net_amount_usd", net_usd),
        ]), events
