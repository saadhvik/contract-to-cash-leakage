from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.inject.money import column_or_default, recompute
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class OverageInjector(LeakageInjector):
    code = "P05"
    target_rate = 0.021
    systematic_share = 0.55

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        # Two eligible populations: dedicated OVERAGE lines (every unit on them
        # is an over-commitment unit), and any line whose billed quantity
        # exceeds the contracted commitment carried on the row.
        if "committed_units" in df.columns:
            qty_over = df["quantity"] > df["committed_units"]
        else:
            qty_over = pl.Series([False] * df.height)
        if "line_type" in df.columns:
            qty_over = qty_over | (df["line_type"] == "OVERAGE")
        return qty_over

    def apply(self, df, idx, rng):
        quantity = column_or_default(df, "quantity", 0.0)
        committed = column_or_default(df, "committed_units", 0.0)
        rate = column_or_default(df, "applied_unit_rate", 0.0)
        overage_rate = column_or_default(df, "overage_rate", 0.0)
        gross = column_or_default(df, "gross_amount", 0.0)
        disc = column_or_default(df, "discount_pct_applied", 0.0)
        fx = column_or_default(df, "fx_rate_to_usd", 1.0)
        net = column_or_default(df, "net_amount", 0.0)
        net_usd = column_or_default(df, "net_amount_usd", 0.0)
        line_type = df["line_type"].to_list() if "line_type" in df.columns else [None] * df.height
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = net_usd[i]
            if line_type[i] == "OVERAGE":
                over_units = quantity[i]
            else:
                over_units = max(quantity[i] - committed[i], 0.0)
            shortfall = overage_rate[i] - rate[i]
            if shortfall <= 0:
                # Contracted overage rate is already the billed rate; the
                # leakage is then a rate shortfall against that same rate.
                shortfall = rate[i] * float(rng.uniform(0.10, 0.35))
            underbill = over_units * shortfall
            gross[i], net[i], net_usd[i] = recompute(gross[i] - underbill, disc[i], fx[i])
            if quantity[i]:
                rate[i] = round(gross[i] / quantity[i], 4)
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P05-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P05_OVERAGE,
                leakage_amount_usd=Decimal(str(round(net_usd[i] - pre, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="SYS_LEGACY_BILL" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T2_STATISTICAL,
                injection_run_id="RUN-P05", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(net_usd[i], 2))),
            ))
        return df.with_columns([
            pl.Series("applied_unit_rate", rate),
            pl.Series("gross_amount", gross),
            pl.Series("net_amount", net),
            pl.Series("net_amount_usd", net_usd),
        ]), events
