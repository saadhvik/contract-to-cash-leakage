from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.inject.money import column_or_default, recompute
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class SlaCreditInjector(LeakageInjector):
    code = "P03"
    target_rate = 0.028
    systematic_share = 0.40

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["line_type"] == "SLA_CREDIT"

    def apply(self, df, idx, rng):
        # An SLA credit line is a negative-amount line. An unjustified excess
        # credit makes gross more negative; rate/net/net_usd follow from it.
        quantity = column_or_default(df, "quantity", 1.0)
        rate = column_or_default(df, "applied_unit_rate", 0.0)
        gross = column_or_default(df, "gross_amount", 0.0)
        disc = column_or_default(df, "discount_pct_applied", 0.0)
        fx = column_or_default(df, "fx_rate_to_usd", 1.0)
        net = column_or_default(df, "net_amount", 0.0)
        net_usd = column_or_default(df, "net_amount_usd", 0.0)
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = net_usd[i]
            excess_credit = abs(gross[i]) * float(rng.uniform(0.10, 0.40))
            gross[i], net[i], net_usd[i] = recompute(gross[i] - excess_credit, disc[i], fx[i])
            if quantity[i]:
                rate[i] = round(gross[i] / quantity[i], 4)
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P03-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P03_SLA_CREDIT,
                leakage_amount_usd=Decimal(str(round(net_usd[i] - pre, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="SYS_LEGACY_BILL" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P03", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(net_usd[i], 2))),
            ))
        return df.with_columns([
            pl.Series("applied_unit_rate", rate),
            pl.Series("gross_amount", gross),
            pl.Series("net_amount", net),
            pl.Series("net_amount_usd", net_usd),
        ]), events
