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

    # Illustrative annual cost of capital used to price the days of extra float
    # granted by the unauthorized payment-terms drift.
    ANNUAL_CARRY_RATE = 0.08

    def _invoice_totals(self, df: pl.DataFrame) -> dict:
        if "invoice_id" not in df.columns or "net_amount_usd" not in df.columns:
            return {}
        agg = df.group_by("invoice_id").agg(pl.col("net_amount_usd").sum().alias("total"))
        return dict(zip(agg["invoice_id"].to_list(), agg["total"].to_list()))

    def apply(self, df, idx, rng):
        net_days = df["net_days_invoiced"].to_list() if "net_days_invoiced" in df.columns else [30] * df.height
        totals = self._invoice_totals(df)
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = net_days[i]
            drift_days = int(rng.choice([15, 30]))
            net_days[i] = pre + drift_days
            invoice_id = df["invoice_id"][i] if "invoice_id" in df.columns else None
            # Carry cost scales with the invoice's own value, so P04's dollar
            # impact responds to invoice size instead of being a flat $22.50/$45.
            invoice_total = abs(float(totals.get(invoice_id, 0.0)))
            carry_cost = round(
                invoice_total * (self.ANNUAL_CARRY_RATE / 365.0) * float(drift_days), 2
            )
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P04-{i}", invoice_line_id=None,
                invoice_id=invoice_id,
                pattern_code=PatternCode.P04_PAYMENT_TERMS,
                leakage_amount_usd=Decimal(str(round(-carry_cost, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="BU_NORTHEAST" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P04", pre_injection_value=Decimal(str(pre)),
                post_injection_value=Decimal(str(net_days[i])),
            ))
        return df.with_columns(pl.Series("net_days_invoiced", net_days)), events
