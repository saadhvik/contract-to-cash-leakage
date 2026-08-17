from __future__ import annotations
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator

ISO_CURRENCIES = {"USD", "EUR", "GBP"}
ISO_COUNTRIES = {"US", "GB", "DE", "FR", "IE", "NL", "CA"}


class TermType(str, Enum):
    T1_TERM = "T1"
    T2_RENEWAL = "T2"
    T3_PAYMENT = "T3"
    T4_RATE = "T4"
    T5_ESCALATION = "T5"
    T6_VOLUME = "T6"
    T7_DISCOUNT = "T7"
    T8_SLA = "T8"


class LineType(str, Enum):
    BASE = "BASE"
    OVERAGE = "OVERAGE"
    SLA_CREDIT = "SLA_CREDIT"
    ADJUSTMENT = "ADJUSTMENT"
    PRORATION = "PRORATION"


class PatternCode(str, Enum):
    P01_ESCALATION = "P01"
    P02_DISCOUNT = "P02"
    P03_SLA_CREDIT = "P03"
    P04_PAYMENT_TERMS = "P04"
    P05_OVERAGE = "P05"


class DetectabilityTier(str, Enum):
    T1_DETERMINISTIC = "T1"
    T2_STATISTICAL = "T2"
    T3_NOISE_FLOOR = "T3"


class LabelProvenance(str, Enum):
    CUAD_HUMAN = "CUAD_HUMAN"
    PROJECT_GOLD = "PROJECT_GOLD"


class DimBusinessUnit(BaseModel):
    business_unit_id: str
    business_unit_name: str
    region: str


class DimCustomer(BaseModel):
    customer_id: str = Field(pattern=r"^CUST-[0-9A-Fa-f]{8}$")
    legal_entity_name: str
    business_unit_id: str
    sector_code: str
    country_code: str
    billing_currency: str
    customer_since_date: date
    source_system: str

    @field_validator("billing_currency")
    @classmethod
    def currency_in_set(cls, v: str) -> str:
        if v not in ISO_CURRENCIES:
            raise ValueError(f"billing_currency {v!r} not in {ISO_CURRENCIES}")
        return v

    @field_validator("country_code")
    @classmethod
    def country_in_set(cls, v: str) -> str:
        if v not in ISO_COUNTRIES:
            raise ValueError(f"country_code {v!r} not in {ISO_COUNTRIES}")
        return v


class DimContract(BaseModel):
    contract_id: str
    cuad_source_file: str
    customer_id: str
    effective_date: date
    initial_term_months: int
    auto_renew: bool
    notice_days: Optional[int] = None
    contract_status: str
    schema_version: str = "1.0.0"

    @field_validator("initial_term_months")
    @classmethod
    def term_in_set(cls, v: int) -> int:
        if v not in {12, 24, 36, 60}:
            raise ValueError(f"initial_term_months {v} not in {{12,24,36,60}}")
        return v

    @model_validator(mode="after")
    def notice_days_required_iff_auto_renew(self):
        if self.auto_renew and self.notice_days is None:
            raise ValueError("notice_days required when auto_renew is True")
        if not self.auto_renew and self.notice_days is not None:
            raise ValueError("notice_days must be null when auto_renew is False")
        return self


class ContractTermsGold(BaseModel):
    term_id: str
    contract_id: str
    term_type: TermType
    uom: Optional[str] = None
    unit_price: Optional[Decimal] = None
    currency: Optional[str] = None
    index_code: Optional[str] = None
    escalation_pct: Optional[Decimal] = None
    cap_pct: Optional[Decimal] = None
    floor_pct: Optional[Decimal] = None
    anniversary_month: Optional[int] = None
    net_days: Optional[int] = None
    committed_units: Optional[Decimal] = None
    overage_rate: Optional[Decimal] = None
    tier_thresholds: Optional[list[Decimal]] = None
    discount_pct: Optional[list[Decimal]] = None
    max_discount_pct: Optional[Decimal] = None
    credit_schedule: Optional[list[dict]] = None
    credit_cap_pct: Optional[Decimal] = None
    label_provenance: LabelProvenance
    valid_from: date
    valid_to: Optional[date] = None

    @field_validator("escalation_pct")
    @classmethod
    def escalation_bounds(cls, v: Optional[Decimal]) -> Optional[Decimal]:
        if v is not None and not (Decimal("0") <= v <= Decimal("0.15")):
            raise ValueError(f"escalation_pct {v} outside [0, 0.15]")
        return v

    @model_validator(mode="after")
    def floor_not_above_cap(self):
        if self.floor_pct is not None and self.cap_pct is not None:
            if self.floor_pct > self.cap_pct:
                raise ValueError("floor_pct must be <= cap_pct")
        return self


class FctUsageDaily(BaseModel):
    usage_id: str
    subscription_id: str
    usage_date: date
    uom: str
    units: Decimal
    is_business_day: bool
    ingest_batch_id: str

    @field_validator("units")
    @classmethod
    def units_non_negative(cls, v: Decimal) -> Decimal:
        if v < 0:
            raise ValueError("units must be >= 0")
        return v


class FctInvoiceHeader(BaseModel):
    invoice_id: str
    customer_id: str
    invoice_date: date
    currency: str
    total_amount: Decimal


class FctInvoiceLine(BaseModel):
    invoice_line_id: str
    invoice_id: str
    subscription_id: str
    billing_period_start: date
    billing_period_end: date
    line_type: LineType
    quantity: Decimal
    applied_unit_rate: Decimal
    discount_pct_applied: Decimal
    gross_amount: Decimal
    net_amount: Decimal
    currency: str
    fx_rate_to_usd: Decimal
    net_amount_usd: Decimal
    approval_ref: Optional[str] = None
    amendment_id: Optional[str] = None
    case_id: Optional[str] = None
    source_system: str
    gen_run_id: str

    @model_validator(mode="after")
    def period_end_after_start(self):
        if self.billing_period_end <= self.billing_period_start:
            raise ValueError("billing_period_end must be after billing_period_start")
        return self

    @model_validator(mode="after")
    def net_matches_discount_arithmetic(self):
        expected = (self.gross_amount * (Decimal("1") - self.discount_pct_applied)).quantize(
            Decimal("0.01")
        )
        if abs(self.net_amount - expected) > Decimal("0.01"):
            raise ValueError(
                f"net_amount {self.net_amount} does not match gross*(1-discount) = {expected}"
            )
        return self


class FctPayment(BaseModel):
    payment_id: str
    invoice_id: str
    paid_date: date
    amount: Decimal


class FctSlaBreach(BaseModel):
    breach_id: str
    subscription_id: str
    period_start: date
    period_end: date
    metric: str
    shortfall_pct: Decimal


class FctCreditMemo(BaseModel):
    credit_memo_id: str
    invoice_id: str
    amount: Decimal
    case_id: Optional[str] = None


class GoldLeakageEvent(BaseModel):
    event_id: str
    invoice_line_id: Optional[str] = None
    invoice_id: Optional[str] = None
    pattern_code: PatternCode
    leakage_amount_usd: Decimal
    is_systematic: bool
    systematic_cohort: Optional[str] = None
    detectability_tier: DetectabilityTier
    injection_run_id: str
    pre_injection_value: Decimal
    post_injection_value: Decimal

    @field_validator("leakage_amount_usd")
    @classmethod
    def nonzero(cls, v: Decimal) -> Decimal:
        if v == 0:
            raise ValueError("leakage_amount_usd must not be zero")
        return v
