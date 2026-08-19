from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class PaymentTermsInjector(LeakageInjector):
    code = "P04"
    target_rate = 0.039
    systematic_share = 0.70

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        invoice_first = df["invoice_id"].is_first_distinct() if "invoice_id" in df.columns else pl.Series([True] * df.height)
        return invoice_first

    def apply(self, df, idx, rng):
        net_days = df["net_days_invoiced"].to_list() if "net_days_invoiced" in df.columns else [30] * df.height
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = net_days[i]
            drift_days = int(rng.choice([15, 30]))
            net_days[i] = pre + drift_days
            carry_cost = round(float(drift_days) * 1.5, 2)  # illustrative carry-cost proxy
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P04-{i}", invoice_line_id=None,
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P04_PAYMENT_TERMS,
                leakage_amount_usd=Decimal(str(round(-carry_cost, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="BU_NORTHEAST" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P04", pre_injection_value=Decimal(str(pre)),
                post_injection_value=Decimal(str(net_days[i])),
            ))
        return df.with_columns(pl.Series("net_days_invoiced", net_days)), events
