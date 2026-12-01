from __future__ import annotations
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN
import polars as pl

from c2c.contracts.models import FctInvoiceLine, LineType, TermType, ContractTermsGold

_MONEY_Q = Decimal("0.01")
_RATE_Q = Decimal("0.0001")


def _round_money(v: Decimal) -> Decimal:
    return v.quantize(_MONEY_Q, rounding=ROUND_HALF_EVEN)


def _round_rate(v: Decimal) -> Decimal:
    return v.quantize(_RATE_Q, rounding=ROUND_HALF_EVEN)


def _elapsed_anniversaries(effective_date: date, as_of: date) -> int:
    years = as_of.year - effective_date.year
    if (as_of.month, as_of.day) < (effective_date.month, effective_date.day):
        years -= 1
    return max(0, years)


def _indexed_factor(cpi_series: pl.DataFrame | None, index_code: str,
                     effective_date: date, as_of: date,
                     cap: Decimal, floor: Decimal) -> Decimal:
    if index_code == "FIXED" or cpi_series is None:
        return Decimal("1.0")
    base_row = cpi_series.filter(pl.col("date") <= effective_date.isoformat()).tail(1)
    cur_row = cpi_series.filter(pl.col("date") <= as_of.isoformat()).tail(1)
    if base_row.height == 0 or cur_row.height == 0:
        return Decimal("1.0")
    base_val = Decimal(str(base_row["value"][0]))
    cur_val = Decimal(str(cur_row["value"][0]))
    raw_growth = (cur_val - base_val) / base_val if base_val != 0 else Decimal("0")
    bounded = max(floor, min(cap, raw_growth))
    return Decimal("1.0") + bounded


def _tier_lookup(thresholds: list[Decimal], discounts: list[Decimal], ytd_units: Decimal) -> Decimal:
    applicable = Decimal("0")
    for threshold, disc in zip(thresholds, discounts):
        if ytd_units >= threshold:
            applicable = disc
    return applicable


def _sla_band_lookup(credit_schedule: list[dict], shortfall_pct: Decimal) -> dict:
    """Select the most severe SLA band whose threshold the shortfall meets.

    Each band may declare `shortfall_threshold_pct`; where it is absent the
    band's own `credit_pct` is used as the threshold proxy (schedules order
    severity by credit size). Bands are evaluated ascending, so a shortfall
    below every threshold falls back to the least severe band -- previously
    this loop unconditionally selected the LAST band (see Ruling 3).
    """
    banded: list[tuple[Decimal, dict]] = []
    for band in credit_schedule:
        threshold = band.get("shortfall_threshold_pct", band.get("credit_pct", 0))
        banded.append((Decimal(str(threshold)), band))
    banded.sort(key=lambda pair: pair[0])
    chosen = banded[0][1]
    for threshold, band in banded:
        if shortfall_pct >= threshold:
            chosen = band
    return chosen


def rate_period(
    terms_by_type: dict,
    usage_month_units: Decimal,
    period_start: date,
    period_end: date,
    subscription_id: str,
    currency: str,
    fx_rate: Decimal,
    cpi_series: pl.DataFrame | None,
    ytd_units: Decimal,
    sla_breaches: list[dict],
    contract_effective_date: date,
    gen_run_id: str = "RUN-BASELINE",
) -> list[FctInvoiceLine]:
    t4 = terms_by_type[TermType.T4_RATE]
    t5 = terms_by_type[TermType.T5_ESCALATION]
    t6 = terms_by_type[TermType.T6_VOLUME]
    t7 = terms_by_type[TermType.T7_DISCOUNT]
    t8 = terms_by_type[TermType.T8_SLA]

    years = _elapsed_anniversaries(contract_effective_date, period_end)
    if t5.index_code == "FIXED":
        factor = (Decimal("1") + t5.escalation_pct) ** years
    else:
        factor = _indexed_factor(cpi_series, t5.index_code, contract_effective_date,
                                  period_end, t5.cap_pct, t5.floor_pct)
    price = _round_rate(t4.unit_price * factor)

    committed = min(usage_month_units, t6.committed_units)
    overage = max(Decimal("0"), usage_month_units - t6.committed_units)

    disc_pct = _tier_lookup(t7.tier_thresholds, t7.discount_pct, ytd_units)
    disc_pct = min(disc_pct, t7.max_discount_pct)

    lines: list[FctInvoiceLine] = []
    idx = 0

    def _mk(line_type: LineType, quantity: Decimal, rate: Decimal, apply_discount: bool = True) -> FctInvoiceLine:
        nonlocal idx
        idx += 1
        gross = _round_money(quantity * rate)
        eff_disc = disc_pct if apply_discount else Decimal("0")
        net = _round_money(gross * (Decimal("1") - eff_disc))
        net_usd = _round_money(net * fx_rate)
        return FctInvoiceLine(
            invoice_line_id=f"IL-{subscription_id}-{period_start.isoformat()}-{idx}",
            invoice_id=f"INV-{subscription_id}-{period_start.isoformat()}",
            subscription_id=subscription_id, billing_period_start=period_start,
            billing_period_end=period_end, line_type=line_type, quantity=quantity,
            applied_unit_rate=rate, discount_pct_applied=eff_disc, gross_amount=gross,
            net_amount=net, currency=currency, fx_rate_to_usd=fx_rate,
            net_amount_usd=net_usd, source_system="SAP_BRIM", gen_run_id=gen_run_id,
        )

    lines.append(_mk(LineType.BASE, committed, price))
    if overage > 0:
        lines.append(_mk(LineType.OVERAGE, overage, t6.overage_rate, apply_discount=False))

    gross_so_far = sum((l.gross_amount for l in lines), Decimal("0"))
    for breach in sla_breaches:
        band = _sla_band_lookup(t8.credit_schedule, Decimal(str(breach["shortfall_pct"])))
        credit_pct = min(Decimal(str(band["credit_pct"])), t8.credit_cap_pct)
        credit_amount = _round_money(gross_so_far * credit_pct)
        idx += 1
        net_usd = _round_money(-credit_amount * fx_rate)
        lines.append(FctInvoiceLine(
            invoice_line_id=f"IL-{subscription_id}-{period_start.isoformat()}-{idx}",
            invoice_id=f"INV-{subscription_id}-{period_start.isoformat()}",
            subscription_id=subscription_id, billing_period_start=period_start,
            billing_period_end=period_end, line_type=LineType.SLA_CREDIT, quantity=Decimal("1"),
            applied_unit_rate=-credit_amount, discount_pct_applied=Decimal("0"),
            gross_amount=-credit_amount, net_amount=-credit_amount, currency=currency,
            fx_rate_to_usd=fx_rate, net_amount_usd=net_usd, source_system="SAP_BRIM",
            gen_run_id=gen_run_id,
        ))

    return lines
