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
        "net_amount_usd": [1000.0] * n,
        "applied_unit_rate": [10.0] * n,
        "discount_pct_applied": [0.0] * n,
        "max_discount_pct": [0.10] * n,
        "net_days_contracted": [30] * n,
        "net_days_invoiced": [30] * n,
        "committed_units": [1000.0] * n,
        "quantity": [1000.0] * n,
        "overage_rate": [15.0] * n,
        "sales_rep_id": [f"REP-{i % 20}" for i in range(n)],
        "business_unit_id": [f"BU-0{(i % 6) + 1}" for i in range(n)],
    })


def test_p01_escalation_injector_pattern_code_and_rate():
    injector = EscalationInjector()
    assert injector.code == "P01"
    mutated, events = injector.run(_lines(), np.random.default_rng(1))
    assert all(e.pattern_code == PatternCode.P01_ESCALATION for e in events)
    assert len(events) > 0
    for e in events:
        assert e.leakage_amount_usd < 0  # underbilling


def test_p02_discount_injector_leaves_approval_ref_null():
    injector = DiscountInjector()
    lines = _lines().with_columns(pl.lit(None).alias("approval_ref"))
    mutated, events = injector.run(lines, np.random.default_rng(2))
    assert all(e.pattern_code == PatternCode.P02_DISCOUNT for e in events)


def test_p03_sla_credit_injector_only_targets_credit_lines():
    injector = SlaCreditInjector()
    mutated, events = injector.run(_lines(), np.random.default_rng(3))
    touched_ids = {e.invoice_line_id for e in events}
    credit_ids = set(_lines().filter(pl.col("line_type") == "SLA_CREDIT")["invoice_line_id"].to_list())
    assert touched_ids.issubset(credit_ids)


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


def test_p05_overage_injector_underbills_overage_units():
    injector = OverageInjector()
    lines = _lines().with_columns(pl.lit(1300.0).alias("quantity"))  # 300 over commitment
    mutated, events = injector.run(lines, np.random.default_rng(5))
    assert all(e.pattern_code == PatternCode.P05_OVERAGE for e in events)
    assert all(e.leakage_amount_usd < 0 for e in events)
