from __future__ import annotations
import argparse
from datetime import date, datetime, timezone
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


def run_generate(cfg: DictConfig, out_dir: Path) -> dict:
    portfolio = build_portfolio(cfg, cache_dir=Path("data/reference"))
    terms = generate_gold_terms(portfolio.contracts, cfg)

    terms_by_contract: dict[str, dict] = {}
    for t in terms:
        terms_by_contract.setdefault(t.contract_id, {})[t.term_type] = t

    period_start = date.fromisoformat(str(cfg.period.start))
    period_end = date.fromisoformat(str(cfg.period.end))
    usage = generate_usage(portfolio.subscriptions, terms, cfg, start=period_start, end=period_end)

    contract_by_customer = {c.customer_id: c for c in portfolio.contracts}
    sub_to_contract = dict(zip(portfolio.subscriptions["subscription_id"].to_list(),
                                 portfolio.subscriptions["contract_id"].to_list()))
    contract_effective = {c.contract_id: c.effective_date for c in portfolio.contracts}

    all_lines = []
    monthly_usage = usage.group_by("subscription_id").agg(pl.col("units").sum().alias("month_units"))
    usage_by_sub = dict(zip(monthly_usage["subscription_id"].to_list(), monthly_usage["month_units"].to_list()))

    for sub_id, contract_id in sub_to_contract.items():
        t_by_type = terms_by_contract.get(contract_id, {})
        if TermType.T4_RATE not in t_by_type:
            continue
        month_units = Decimal(str(usage_by_sub.get(sub_id, 0)))
        lines = rate_period(
            terms_by_type=t_by_type, usage_month_units=month_units,
            period_start=period_start, period_end=period_end,
            subscription_id=sub_id, currency="USD", fx_rate=Decimal("1.0"),
            cpi_series=None, ytd_units=month_units, sla_breaches=[],
            contract_effective_date=contract_effective.get(contract_id, period_start),
        )
        all_lines.extend(lines)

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

    lines_df = lines_df.with_columns([
        pl.col("committed_units").fill_null(0.0) if "committed_units" in lines_df.columns else pl.lit(0.0).alias("committed_units"),
    ]) if "committed_units" in lines_df.columns else lines_df.with_columns(pl.lit(1e12).alias("committed_units"))
    if "overage_rate" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.col("applied_unit_rate").alias("overage_rate"))
    if "sales_rep_id" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.lit("REP-000").alias("sales_rep_id"))
    if "business_unit_id" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.lit("BU-01").alias("business_unit_id"))
    if "net_days_invoiced" not in lines_df.columns:
        lines_df = lines_df.with_columns(pl.lit(30).alias("net_days_invoiced"))

    registry = InjectorRegistry()
    for injector in [EscalationInjector(), DiscountInjector(), SlaCreditInjector(),
                       PaymentTermsInjector(), OverageInjector()]:
        registry.register(injector)
    injected_df, gt_events, collisions = registry.run_all(lines_df, root_seed=int(cfg.root_seed))

    out_dir = Path(out_dir)
    write_bronze_tables({"fct_invoice_line": injected_df}, out_dir)
    write_ground_truth_register(gt_events, out_dir / "gold_leakage_event" / "part-0.parquet")

    manifest = build_manifest({"fct_invoice_line": injected_df}, cfg,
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
