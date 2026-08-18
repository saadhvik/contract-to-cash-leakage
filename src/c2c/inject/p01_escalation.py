from decimal import Decimal
import numpy as np
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class EscalationInjector(LeakageInjector):
    code = "P01"
    target_rate = 0.032
    systematic_share = 0.65

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["line_type"] == "BASE"

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        events = []
        n_systematic = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_systematic])
        for i in idx:
            pre = amounts[i]
            holdback_pct = float(rng.uniform(0.02, 0.06))
            delta = pre * holdback_pct
            amounts[i] = pre - delta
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
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns(pl.Series("net_amount_usd", amounts)), events
