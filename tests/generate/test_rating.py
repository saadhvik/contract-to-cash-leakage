from datetime import date
from decimal import Decimal
from c2c.contracts.models import ContractTermsGold, TermType, LabelProvenance, LineType
from c2c.generate.rating import rate_period


def _term(term_type, **kwargs):
    base = dict(
        term_id=f"T-{term_type.value}", contract_id="CONTR-1", term_type=term_type,
        label_provenance=LabelProvenance.CUAD_HUMAN, valid_from=date(2023, 1, 1),
    )
    base.update(kwargs)
    return ContractTermsGold(**base)


def _base_terms():
    return {
        TermType.T4_RATE: _term(TermType.T4_RATE, uom="UNIT", unit_price=Decimal("10.00"), currency="USD"),
        TermType.T5_ESCALATION: _term(TermType.T5_ESCALATION, index_code="FIXED",
                                       escalation_pct=Decimal("0.00"), cap_pct=Decimal("0.10"),
                                       floor_pct=Decimal("0.00"), anniversary_month=1),
        TermType.T6_VOLUME: _term(TermType.T6_VOLUME, committed_units=Decimal("1000"),
                                   overage_rate=Decimal("15.00"), tier_thresholds=[Decimal("1000")]),
        TermType.T7_DISCOUNT: _term(TermType.T7_DISCOUNT, tier_thresholds=[Decimal("500")],
                                     discount_pct=[Decimal("0.00")], max_discount_pct=Decimal("0.10")),
        TermType.T8_SLA: _term(TermType.T8_SLA, credit_schedule=[
            {"breach_band": "MINOR", "credit_pct": 0.02}], credit_cap_pct=Decimal("0.20")),
    }


def test_rate_period_no_overage_no_breach():
    lines = rate_period(
        terms_by_type=_base_terms(), usage_month_units=Decimal("800"),
        period_start=date(2023, 1, 1), period_end=date(2023, 1, 31),
        subscription_id="SUB-1", currency="USD", fx_rate=Decimal("1.0"),
        cpi_series=None, ytd_units=Decimal("800"), sla_breaches=[],
        contract_effective_date=date(2023, 1, 1),
    )
    assert len(lines) == 1
    assert lines[0].line_type == LineType.BASE
    assert lines[0].quantity == Decimal("800")
    assert lines[0].net_amount_usd == Decimal("8000.00")


def test_rate_period_with_overage_at_overage_rate():
    lines = rate_period(
        terms_by_type=_base_terms(), usage_month_units=Decimal("1200"),
        period_start=date(2023, 1, 1), period_end=date(2023, 1, 31),
        subscription_id="SUB-1", currency="USD", fx_rate=Decimal("1.0"),
        cpi_series=None, ytd_units=Decimal("1200"), sla_breaches=[],
        contract_effective_date=date(2023, 1, 1),
    )
    types = {l.line_type for l in lines}
    assert LineType.OVERAGE in types
    overage_line = next(l for l in lines if l.line_type == LineType.OVERAGE)
    assert overage_line.quantity == Decimal("200")
    assert overage_line.applied_unit_rate == Decimal("15.00")


def test_rate_period_sla_credit_only_on_actual_breach():
    terms = _base_terms()
    lines_no_breach = rate_period(
        terms_by_type=terms, usage_month_units=Decimal("800"),
        period_start=date(2023, 1, 1), period_end=date(2023, 1, 31),
        subscription_id="SUB-1", currency="USD", fx_rate=Decimal("1.0"),
        cpi_series=None, ytd_units=Decimal("800"), sla_breaches=[],
        contract_effective_date=date(2023, 1, 1),
    )
    assert not any(l.line_type == LineType.SLA_CREDIT for l in lines_no_breach)

    lines_with_breach = rate_period(
        terms_by_type=terms, usage_month_units=Decimal("800"),
        period_start=date(2023, 1, 1), period_end=date(2023, 1, 31),
        subscription_id="SUB-1", currency="USD", fx_rate=Decimal("1.0"),
        cpi_series=None, ytd_units=Decimal("800"),
        sla_breaches=[{"shortfall_pct": 0.03}],
        contract_effective_date=date(2023, 1, 1),
    )
    assert any(l.line_type == LineType.SLA_CREDIT for l in lines_with_breach)
