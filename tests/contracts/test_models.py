from decimal import Decimal
from datetime import date
import pytest
from pydantic import ValidationError
from c2c.contracts.models import (
    DimCustomer, DimContract, ContractTermsGold, TermType,
    FctInvoiceLine, LineType, GoldLeakageEvent, PatternCode, DetectabilityTier,
)


def test_dim_customer_valid():
    c = DimCustomer(
        customer_id="CUST-0000001A", legal_entity_name="Acme Corp",
        business_unit_id="BU-01", sector_code="TECH", country_code="US",
        billing_currency="USD", customer_since_date=date(2023, 1, 1),
        source_system="SAP_BRIM",
    )
    assert c.customer_id.startswith("CUST-")


def test_dim_customer_rejects_bad_currency():
    with pytest.raises(ValidationError):
        DimCustomer(
            customer_id="CUST-0000001A", legal_entity_name="Acme Corp",
            business_unit_id="BU-01", sector_code="TECH", country_code="US",
            billing_currency="XXX", customer_since_date=date(2023, 1, 1),
            source_system="SAP_BRIM",
        )


def test_contract_terms_gold_escalation_bounds():
    with pytest.raises(ValidationError):
        ContractTermsGold(
            term_id="TERM-001", contract_id="C-001", term_type=TermType.T5_ESCALATION,
            index_code="FIXED", escalation_pct=Decimal("0.50"),  # > 0.15 max
            cap_pct=Decimal("0.10"), floor_pct=Decimal("0.0"),
            anniversary_month=1, label_provenance="PROJECT_GOLD",
            valid_from=date(2023, 1, 1), valid_to=None,
        )


def test_contract_terms_gold_floor_must_not_exceed_cap():
    with pytest.raises(ValidationError):
        ContractTermsGold(
            term_id="TERM-002", contract_id="C-001", term_type=TermType.T5_ESCALATION,
            index_code="FIXED", escalation_pct=Decimal("0.03"),
            cap_pct=Decimal("0.05"), floor_pct=Decimal("0.10"),  # floor > cap
            anniversary_month=1, label_provenance="PROJECT_GOLD",
            valid_from=date(2023, 1, 1), valid_to=None,
        )


def test_fct_invoice_line_net_amount_must_match_arithmetic():
    with pytest.raises(ValidationError):
        FctInvoiceLine(
            invoice_line_id="IL-1", invoice_id="INV-1", subscription_id="SUB-1",
            billing_period_start=date(2023, 1, 1), billing_period_end=date(2023, 1, 31),
            line_type=LineType.BASE, quantity=Decimal("10"),
            applied_unit_rate=Decimal("100.00"), discount_pct_applied=Decimal("0.0"),
            gross_amount=Decimal("1000.00"), net_amount=Decimal("999.00"),  # wrong
            currency="USD", fx_rate_to_usd=Decimal("1.0"),
            net_amount_usd=Decimal("999.00"), source_system="SAP_BRIM",
            gen_run_id="RUN-1",
        )


def test_gold_leakage_event_valid():
    e = GoldLeakageEvent(
        event_id="EVT-1", invoice_line_id="IL-1", invoice_id="INV-1",
        pattern_code=PatternCode.P01_ESCALATION, leakage_amount_usd=Decimal("-150.00"),
        is_systematic=True, systematic_cohort="BU_NORTHEAST",
        detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
        injection_run_id="RUN-1", pre_injection_value=Decimal("1150.00"),
        post_injection_value=Decimal("1000.00"),
    )
    assert e.leakage_amount_usd < 0
