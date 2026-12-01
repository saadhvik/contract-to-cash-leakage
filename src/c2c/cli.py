from __future__ import annotations
import argparse
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import subprocess
import polars as pl
from omegaconf import DictConfig, OmegaConf

from c2c.generate.portfolio import build_portfolio
from c2c.generate.terms import generate_gold_terms
from c2c.generate.usage import generate_usage
from c2c.generate.rating import rate_period
from c2c.generate.legitimate import apply_legitimate_deviations
from c2c.generate.ledger import write_bronze_tables
from c2c.generate.rng import child_rng
from c2c.validate.tieout import tieout_variance
from c2c.inject.base import InjectorRegistry
from c2c.inject.p01_escalation import EscalationInjector
from c2c.inject.p02_discount import DiscountInjector
from c2c.inject.p03_sla_credit import SlaCreditInjector
from c2c.inject.p04_payment_terms import PaymentTermsInjector
from c2c.inject.p05_overage import OverageInjector
from c2c.inject.ledger_gt import write_ground_truth_register
from c2c.manifest import build_manifest
from c2c.contracts.models import TermType


def _git_code_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "UNKNOWN"


_FX_RATES: dict[str, Decimal] = {
    # Illustrative fixed rates for synthetic data; a real pipeline would source
    # a dated FX table. Non-USD lines must NOT all carry fx_rate_to_usd == 1.0.
    "USD": Decimal("1.0"),
    "EUR": Decimal("1.08"),
    "GBP": Decimal("1.27"),
}

# Probability that a given (subscription, billing month) had a contractual SLA
# breach. Without any breaches, rate_period emits no SLA_CREDIT lines at all and
# the P03 injector has an empty eligible population.
_SLA_BREACH_PROB = 0.08


def _month_windows(start: date, end: date) -> list[tuple[date, date]]:
    """Billing months covering [start, end], as (period_start, period_end) pairs.

    Billing is monthly (per the design and the datasheet's line-count figures),
    so the pipeline rates each subscription once per month rather than once for
    the whole scenario period.
    """
    windows: list[tuple[date, date]] = []
    year, month = start.year, start.month
    while date(year, month, 1) <= end:
        first = date(year, month, 1)
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        last = date(next_year, next_month, 1) - timedelta(days=1)
        windows.append((max(first, start), min(last, end)))
        year, month = next_year, next_month
    # A one-day window would fail FctInvoiceLine's period_end > period_start rule.
    return [(s, e) for s, e in windows if e > s]


def _models_to_frame(models: list) -> pl.DataFrame:
    rows = [m.model_dump(mode="json") for m in models]
    try:
        return pl.DataFrame(rows)
    except Exception:
        import json
        flattened = [
            {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
            for row in rows
        ]
        return pl.DataFrame(flattened)


def run_generate(cfg: DictConfig, out_dir: Path) -> dict:
    portfolio = build_portfolio(cfg, cache_dir=Path("data/reference"))
    terms = generate_gold_terms(portfolio.contracts, cfg)

    terms_by_contract: dict[str, dict] = {}
    for t in terms:
        terms_by_contract.setdefault(t.contract_id, {})[t.term_type] = t

    period_start = date.fromisoformat(str(cfg.period.start))
    period_end = date.fromisoformat(str(cfg.period.end))
    usage = generate_usage(portfolio.subscriptions, terms, cfg, start=period_start, end=period_end)

    sub_to_contract = dict(zip(portfolio.subscriptions["subscription_id"].to_list(),
                                 portfolio.subscriptions["contract_id"].to_list()))
    sub_to_customer = dict(zip(portfolio.subscriptions["subscription_id"].to_list(),
                                 portfolio.subscriptions["customer_id"].to_list()))
    contract_effective = {c.contract_id: c.effective_date for c in portfolio.contracts}
    customer_currency = {c.customer_id: c.billing_currency for c in portfolio.customers}
    customer_bu = {c.customer_id: c.business_unit_id for c in portfolio.customers}
    committed_by_contract = {
        t.contract_id: float(t.committed_units)
        for t in terms if t.term_type == TermType.T6_VOLUME and t.committed_units is not None
    }

    # Usage aggregated to the billing-month grain the rating engine consumes.
    monthly_usage = (
        usage.with_columns([
            pl.col("usage_date").dt.year().alias("_y"), pl.col("usage_date").dt.month().alias("_m"),
        ])
        .group_by(["subscription_id", "_y", "_m"])
        .agg(pl.col("units").sum().alias("month_units"))
    )
    usage_by_sub_month = {
        (r["subscription_id"], r["_y"], r["_m"]): r["month_units"]
        for r in monthly_usage.iter_rows(named=True)
    }

    windows = _month_windows(period_start, period_end)
    sla_rng = child_rng("sla_breach", root_seed=int(cfg.root_seed))

    all_lines = []
    committed_per_line: list[float] = []
    bu_per_line: list[str] = []
    ytd: dict[tuple[str, int], float] = {}
    for sub_id, contract_id in sub_to_contract.items():
        t_by_type = terms_by_contract.get(contract_id, {})
        if TermType.T4_RATE not in t_by_type:
            continue
        customer_id = sub_to_customer.get(sub_id)
        currency = customer_currency.get(customer_id, "USD")
        fx_rate = _FX_RATES.get(currency, Decimal("1.0"))
        committed = committed_by_contract.get(contract_id, 0.0)
        business_unit_id = customer_bu.get(customer_id, "BU-01")
        for win_start, win_end in windows:
            units = usage_by_sub_month.get((sub_id, win_start.year, win_start.month), 0.0)
            ytd_key = (sub_id, win_start.year)
            ytd[ytd_key] = ytd.get(ytd_key, 0.0) + units
            # Lightweight SLA breach fact: enough to make SLA_CREDIT lines (and
            # therefore P03) exercisable. A full fct_sla_breach table is a
            # Phase-1 follow-up, not needed for the causal chain here.
            breaches = []
            if float(sla_rng.random()) < _SLA_BREACH_PROB:
                breaches.append({
                    "breach_id": f"BR-{sub_id}-{win_start.isoformat()}",
                    "subscription_id": sub_id,
                    "shortfall_pct": round(float(sla_rng.uniform(0.005, 0.20)), 4),
                })
            lines = rate_period(
                terms_by_type=t_by_type, usage_month_units=Decimal(str(units)),
                period_start=win_start, period_end=win_end,
                subscription_id=sub_id, currency=currency, fx_rate=fx_rate,
                cpi_series=None, ytd_units=Decimal(str(ytd[ytd_key])), sla_breaches=breaches,
                contract_effective_date=contract_effective.get(contract_id, period_start),
            )
            all_lines.extend(lines)
            committed_per_line.extend([committed] * len(lines))
            bu_per_line.extend([business_unit_id] * len(lines))

    lines_df = pl.DataFrame([l.model_dump(mode="json") for l in all_lines])
    # model_dump(mode="json") serializes Decimal fields as strings; cast them back
    # to numeric so downstream injectors (Task 11-15) can do float arithmetic on them.
    _decimal_cols = ["quantity", "applied_unit_rate", "discount_pct_applied", "gross_amount",
                      "net_amount", "fx_rate_to_usd", "net_amount_usd"]
    lines_df = lines_df.with_columns([
        pl.col(c).cast(pl.Float64) for c in _decimal_cols if c in lines_df.columns
    ])
    variance = tieout_variance(lines_df)
    if variance != Decimal("0"):
        raise AssertionError(f"Clean-world tie-out variance is {variance}, expected 0. "
                              "Do not proceed to injection (see spec G2).")

    lines_df = apply_legitimate_deviations(lines_df, cfg)

    # Real per-line contract commitment (from the T6 volume term the rating
    # engine already used) instead of a 1e12 placeholder, which made P05's
    # `quantity > committed_units` eligibility mask universally false.
    lines_df = lines_df.with_columns([
        pl.Series("committed_units", committed_per_line, dtype=pl.Float64),
        pl.Series("business_unit_id", bu_per_line),
    ])
    if "overage_rate" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.col("applied_unit_rate").alias("overage_rate"))
    if "sales_rep_id" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.lit("REP-000").alias("sales_rep_id"))
    if "net_days_invoiced" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.lit(30).alias("net_days_invoiced"))

    registry = InjectorRegistry()
    for injector in [EscalationInjector(), DiscountInjector(), SlaCreditInjector(),
                       PaymentTermsInjector(), OverageInjector()]:
        registry.register(injector)
    injected_df, gt_events, collisions = registry.run_all(lines_df, root_seed=int(cfg.root_seed))

    out_dir = Path(out_dir)
    # Partition the fact table by billing year + business unit, the grain the
    # design doc calls for. `billing_year` is derived, not injected into, the
    # line schema.
    injected_df = injected_df.with_columns(
        pl.col("billing_period_start").str.slice(0, 4).alias("billing_year")
        if injected_df.schema["billing_period_start"] == pl.Utf8
        else pl.col("billing_period_start").dt.year().cast(pl.Utf8).alias("billing_year")
    )
    tables = {
        "fct_invoice_line": injected_df,
        "dim_customer": _models_to_frame(portfolio.customers),
        "dim_contract": _models_to_frame(portfolio.contracts),
        "dim_business_unit": _models_to_frame(portfolio.business_units),
        "contract_terms_gold": _models_to_frame(terms),
    }
    write_bronze_tables(
        tables, out_dir,
        partition_by={"fct_invoice_line": ["billing_year", "business_unit_id"]},
    )
    write_ground_truth_register(gt_events, out_dir / "gold_leakage_event" / "part-0.parquet")

    manifest = build_manifest(tables, cfg,
                                root_seed=int(cfg.root_seed), code_hash=_git_code_hash())
    manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()

    return {
        "tieout_variance_pre_injection": variance,
        "manifest": manifest,
        "ground_truth_events": gt_events,
        "collisions": collisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="c2c")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--scenario", default="conf/scenario/base.yaml")
    gen.add_argument("--out", default="data/bronze")
    cert = sub.add_parser("certify")
    cert.add_argument("--scenario", default="conf/scenario/base.yaml")
    cert.add_argument("--out", default="data/bronze")
    cert.add_argument("--report", default="reports/phase1_ground_truth_certification.html")
    args = parser.parse_args()

    if args.command == "generate":
        cfg = OmegaConf.load(args.scenario)
        result = run_generate(cfg, out_dir=Path(args.out))
        print(f"Generated. Tie-out variance: {result['tieout_variance_pre_injection']}")
        print(f"Ground-truth events: {len(result['ground_truth_events'])}")
        if result["collisions"]:
            print(f"WARNING: {len(result['collisions'])} unintended injection collisions")
    elif args.command == "certify":
        from c2c.certify import run_certify
        from c2c.report import render_certification_report
        cfg = OmegaConf.load(args.scenario)
        result = run_certify(cfg, bronze_dir=Path(args.out))
        render_certification_report(result, Path(args.report))
        print(f"Certification report written to {args.report}")
        if not result["all_gates_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
