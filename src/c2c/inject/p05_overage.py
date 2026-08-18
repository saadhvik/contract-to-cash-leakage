from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class OverageInjector(LeakageInjector):
    code = "P05"
    target_rate = 0.021
    systematic_share = 0.55

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["quantity"] > df["committed_units"]

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        quantity = df["quantity"].to_list()
        committed = df["committed_units"].to_list()
        rate = df["applied_unit_rate"].to_list()
        overage_rate = df["overage_rate"].to_list()
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = amounts[i]
            over_units = quantity[i] - committed[i]
            underbill = over_units * (overage_rate[i] - rate[i])
            amounts[i] = pre - underbill
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P05-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P05_OVERAGE,
                leakage_amount_usd=Decimal(str(round(-underbill, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="SYS_LEGACY_BILL" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T2_STATISTICAL,
                injection_run_id="RUN-P05", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns(pl.Series("net_amount_usd", amounts)), events
