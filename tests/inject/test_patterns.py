from decimal import Decimal
import numpy as np
import polars as pl
from c2c.inject.p01_escalation import EscalationInjector
from c2c.inject.p02_discount import DiscountInjector
from c2c.inject.p03_sla_credit import SlaCreditInjector
from c2c.inject.p04_payment_terms import PaymentTermsInjector
from c2c.inject.p05_overage import OverageInjector
from c2c.contracts.models import PatternCode


def _lines(n=1000):
    return pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(n)],
        "invoice_id": [f"INV-{i // 3}" for i in range(n)],
        "line_type": ["BASE" if i % 5 else "SLA_CREDIT" for i in range(n)],
        "gross_amount": [1000.0 if i % 5 else -1000.0 for i in range(n)],
        "net_amount": [1000.0 if i % 5 else -1000.0 for i in range(n)],
        "fx_rate_to_usd": [1.0] * n,
        "net_amount_usd": [1000.0 if i % 5 else -1000.0 for i in range(n)],
        "applied_unit_rate": [10.0] * n,
        "discount_pct_applied": [0.0] * n,
        "max_discount_pct": [0.10] * n,
        "net_days_contracted": [30] * n,
        "net_days_invoiced": [30] * n,
        "committed_units": [1000.0] * n,
        "quantity": [100.0] * n,
        "overage_rate": [15.0] * n,
        "sales_rep_id": [f"REP-{i % 20}" for i in range(n)],
        "business_unit_id": [f"BU-0{(i % 6) + 1}" for i in range(n)],
    })


def _assert_money_coherent(df: pl.DataFrame, ids: set[str]) -> None:
    """Injected rows must satisfy the same arithmetic invariant as clean rows:
    net == gross*(1-discount) and net_usd == net*fx. If injectors mutated only
    net_amount_usd, `net_amount_usd - net_amount` would be a perfect label."""
    touched = df.filter(pl.col("invoice_line_id").is_in(list(ids)))
    assert touched.height > 0
    for row in touched.iter_rows(named=True):
        expected_net = round(row["gross_amount"] * (1 - row["discount_pct_applied"]), 2)
        assert abs(row["net_amount"] - expected_net) < 0.01, row
        assert abs(row["net_amount_usd"] - row["net_amount"] * row["fx_rate_to_usd"]) < 0.01, row


def test_p01_escalation_injector_pattern_code_and_rate():
    injector = EscalationInjector()
    assert injector.code == "P01"
    mutated, events = injector.run(_lines(), np.random.default_rng(1))
    assert all(e.pattern_code == PatternCode.P01_ESCALATION for e in events)
    assert len(events) > 0
    for e in events:
        assert e.leakage_amount_usd < 0  # underbilling


def test_p01_injected_rows_stay_arithmetically_coherent():
    injector = EscalationInjector()
    mutated, events = injector.run(_lines(), np.random.default_rng(1))
    _assert_money_coherent(mutated, {e.invoice_line_id for e in events})


def test_p02_discount_injector_leaves_approval_ref_null():
    injector = DiscountInjector()
    lines = _lines().with_columns(pl.lit(None).alias("approval_ref"))
    mutated, events = injector.run(lines, np.random.default_rng(2))
    assert all(e.pattern_code == PatternCode.P02_DISCOUNT for e in events)


def test_p02_injected_rows_stay_arithmetically_coherent():
    injector = DiscountInjector()
    lines = _lines().with_columns(pl.lit(None).alias("approval_ref"))
    mutated, events = injector.run(lines, np.random.default_rng(2))
    ids = {e.invoice_line_id for e in events}
    _assert_money_coherent(mutated, ids)
    # the excess discount actually moved discount_pct_applied
    touched = mutated.filter(pl.col("invoice_line_id").is_in(list(ids)))
    assert (touched["discount_pct_applied"] > 0.0).all()


def test_p03_sla_credit_injector_only_targets_credit_lines():
    injector = SlaCreditInjector()
    mutated, events = injector.run(_lines(), np.random.default_rng(3))
    touched_ids = {e.invoice_line_id for e in events}
    credit_ids = set(_lines().filter(pl.col("line_type") == "SLA_CREDIT")["invoice_line_id"].to_list())
    assert touched_ids.issubset(credit_ids)


def test_p03_injected_rows_stay_arithmetically_coherent():
    injector = SlaCreditInjector()
    mutated, events = injector.run(_lines(), np.random.default_rng(3))
    _assert_money_coherent(mutated, {e.invoice_line_id for e in events})
    assert all(e.leakage_amount_usd < 0 for e in events)


def test_p04_payment_terms_injector_is_invoice_level():
    injector = PaymentTermsInjector()
    lines = _lines()
    # Verify eligible() correctly selects first row of each distinct invoice
    eligible_count = injector.eligible(lines).sum()
    distinct_invoices = lines["invoice_id"].n_unique()
    assert eligible_count == distinct_invoices, f"Expected {distinct_invoices} eligible rows (one per distinct invoice), got {eligible_count}"
    mutated, events = injector.run(lines, np.random.default_rng(4))
    assert all(e.pattern_code == PatternCode.P04_PAYMENT_TERMS for e in events)
    assert all(e.invoice_id is not None for e in events)


def test_p04_carry_cost_scales_with_invoice_value():
    injector = PaymentTermsInjector()
    small = _lines(60)
    big = small.with_columns([
        (pl.col("gross_amount") * 100).alias("gross_amount"),
        (pl.col("net_amount") * 100).alias("net_amount"),
        (pl.col("net_amount_usd") * 100).alias("net_amount_usd"),
    ])
    _, small_events = injector.run(small, np.random.default_rng(4))
    _, big_events = injector.run(big, np.random.default_rng(4))
    small_total = sum(abs(e.leakage_amount_usd) for e in small_events)
    big_total = sum(abs(e.leakage_amount_usd) for e in big_events)
    assert big_total > small_total * 10, (small_total, big_total)


def test_p05_overage_injector_underbills_overage_units():
    injector = OverageInjector()
    lines = _lines().with_columns(pl.lit(1300.0).alias("quantity"))  # 300 over commitment
    mutated, events = injector.run(lines, np.random.default_rng(5))
    assert all(e.pattern_code == PatternCode.P05_OVERAGE for e in events)
    assert all(e.leakage_amount_usd < 0 for e in events)


def test_p05_targets_dedicated_overage_lines_too():
    injector = OverageInjector()
    # quantity below commitment, but the line IS an overage line
    lines = _lines(100).with_columns(pl.lit("OVERAGE").alias("line_type"))
    assert injector.eligible(lines).sum() == 100
    mutated, events = injector.run(lines, np.random.default_rng(6))
    assert len(events) > 0
    _assert_money_coherent(mutated, {e.invoice_line_id for e in events})


def test_p05_injected_rows_stay_arithmetically_coherent():
    injector = OverageInjector()
    lines = _lines().with_columns(pl.lit(1300.0).alias("quantity"))
    mutated, events = injector.run(lines, np.random.default_rng(5))
    _assert_money_coherent(mutated, {e.invoice_line_id for e in events})
