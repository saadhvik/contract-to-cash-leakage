from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class SlaCreditInjector(LeakageInjector):
    code = "P03"
    target_rate = 0.028
    systematic_share = 0.40

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["line_type"] == "SLA_CREDIT"

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = amounts[i]
            excess_credit = abs(pre) * float(rng.uniform(0.10, 0.40))
            amounts[i] = pre - excess_credit  # more negative = bigger unjustified credit
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P03-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P03_SLA_CREDIT,
                leakage_amount_usd=Decimal(str(round(-excess_credit, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="SYS_LEGACY_BILL" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P03", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns(pl.Series("net_amount_usd", amounts)), events
