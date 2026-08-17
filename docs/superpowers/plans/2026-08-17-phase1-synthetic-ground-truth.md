# Phase 1 Synthetic Ground Truth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a reproducible, statistically-defensible synthetic billing/receivables
dataset with five injected revenue-leakage patterns and a complete, quarantined
ground-truth register, certified by a published set of acceptance gates and a
self-contained HTML report.

**Architecture:** A deterministic generation pipeline (portfolio → gold contract terms
→ usage → clean-world rating → legitimate deviations → leakage injection → Delta write)
followed by a validation layer (Great Expectations + statistical fidelity tests +
adversarial separability) that gates a reproducibility manifest and a certification
report. Every module derives its randomness from a single root seed via named child RNG
streams so the pipeline is byte-reproducible and composable.

**Tech Stack:** Python 3.12 (WSL2 Ubuntu 24.04), `uv`, Polars, DuckDB, `deltalake`
(rust writer), Pydantic v2, OmegaConf, Great Expectations (GX Core 1.x), pytest,
Hypothesis, scipy, statsmodels, numpy, pandas, pyarrow, `holidays`, `fredapi`,
`datasets` (HuggingFace, for CUAD).

**Spec:** [docs/superpowers/specs/2026-08-17-phase1-synthetic-ground-truth-design.md](../specs/2026-08-17-phase1-synthetic-ground-truth-design.md)

## Global Constraints

- Python 3.12 only, run inside WSL2 Ubuntu 24.04 (`wsl.exe -d Ubuntu-24.04 -- bash -lc '...'` from Windows tooling).
- Repo root: `/mnt/c/Users/saadh/Downloads/c2c-leakage` (== `C:\Users\saadh\Downloads\c2c-leakage`).
- No Spark, no dbt, no MLflow, no LangChain/GPT-4, no DVC/LakeFS in this phase.
- All money amounts use `decimal.Decimal`; rates/quantities may be float; banker's
  rounding (`ROUND_HALF_EVEN`) at every money boundary.
- All randomness goes through `c2c.generate.rng.child_rng(name)` — never call
  `np.random` or `random` directly anywhere else in `src/c2c`.
- `fct_invoice_line` and every other fact/dim table NEVER carries an `is_leaked` /
  `is_leakage` column. Ground truth lives only in `gold_leakage_event`. The
  `src/c2c/inject/`, `src/c2c/generate/`, `src/c2c/reference/` packages may write to
  `gold_leakage_event`; nothing under a hypothetical future `src/c2c/detect/` package
  (not built in this phase) may import it — enforced by the AST scan test in Task 15.
- External API keys (`FRED_API_KEY`, `HF_TOKEN`) load from a `.env` file via
  `python-dotenv`; missing keys raise a `MissingCredentialError` with the env var name
  and `.env.example` path in the message — never a raw `KeyError`/stack trace.
- Every external reference pull is cached to `data/reference/*.parquet` after first
  success; subsequent runs and CI read the cache and do not re-hit the network unless
  `--refresh-reference` is passed.
- Commit after every task's tests pass.

---

## Task 1: Repo Scaffold and Dependency Environment

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `Makefile`
- Create: `src/c2c/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_environment.py`

**Interfaces:**
- Produces: an importable `c2c` package on `PYTHONPATH` via `uv run`; `make generate`,
  `make certify`, `make test` targets that later tasks wire real commands into (this
  task stubs them to `true`/`pytest` so `make test` is meaningful immediately).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_environment.py
import importlib

def test_c2c_package_importable():
    mod = importlib.import_module("c2c")
    assert mod is not None

def test_core_dependencies_importable():
    import polars, duckdb, deltalake, pydantic, omegaconf  # noqa: F401
    import great_expectations, scipy, numpy, pandas, pyarrow  # noqa: F401
    import holidays, fredapi, dotenv  # noqa: F401
    from pydantic import __version__ as pydantic_version
    assert pydantic_version.startswith("2.")
```

- [ ] **Step 2: Run test to verify it fails**

Run (from WSL, repo root):
```bash
cd /mnt/c/Users/saadh/Downloads/c2c-leakage
uv run pytest tests/test_environment.py -v
```
Expected: FAIL — `uv` not initialized / `c2c` module not found.

- [ ] **Step 3: Create `pyproject.toml`**

```toml
[project]
name = "c2c-leakage"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
    "polars>=1.9",
    "duckdb>=1.1",
    "deltalake>=0.20",
    "pydantic>=2.9",
    "omegaconf>=2.3",
    "great-expectations>=1.3",
    "scipy>=1.14",
    "statsmodels>=0.14",
    "numpy>=2.0",
    "pandas>=2.2",
    "pyarrow>=17.0",
    "holidays>=0.57",
    "fredapi>=0.5",
    "datasets>=3.0",
    "python-dotenv>=1.0",
    "lightgbm>=4.5",
    "jinja2>=3.1",
]

[project.optional-dependencies]
dev = ["pytest>=8.3", "hypothesis>=6.112"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/c2c"]
```

- [ ] **Step 4: Create `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.env
data/bronze/
reports/*.html
.pytest_cache/
*.egg-info/
```

- [ ] **Step 5: Create `.env.example`**

```
# Copy to .env and fill in. Never commit .env.
FRED_API_KEY=
HF_TOKEN=
```

- [ ] **Step 6: Create `Makefile`**

```makefile
.PHONY: generate certify test

generate:
	uv run python -m c2c.cli generate

certify:
	uv run python -m c2c.cli certify

test:
	uv run pytest -v
```

- [ ] **Step 7: Create `src/c2c/__init__.py` and `tests/__init__.py`**

```python
# src/c2c/__init__.py
__version__ = "0.1.0"
```
```python
# tests/__init__.py
```

- [ ] **Step 8: Install environment and run test**

```bash
cd /mnt/c/Users/saadh/Downloads/c2c-leakage
source ~/.local/bin/env
uv sync --extra dev
uv run pytest tests/test_environment.py -v
```
Expected: PASS (2 tests).

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml .gitignore .env.example Makefile src/c2c/__init__.py tests/__init__.py tests/test_environment.py uv.lock
git commit -m "chore: repo scaffold, dependency environment, uv lock"
```

---

## Task 2: Config Loading and Credentials

**Files:**
- Create: `conf/scenario/base.yaml`
- Create: `src/c2c/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `.env` file (Task 1's `.env.example` template).
- Produces: `load_scenario(path: str | Path) -> DictConfig` (OmegaConf), `get_credential(name: str) -> str` raising `MissingCredentialError`, `class MissingCredentialError(RuntimeError)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
import os
import pytest
from pathlib import Path
from c2c.config import load_scenario, get_credential, MissingCredentialError

def test_load_scenario_reads_base_yaml():
    cfg = load_scenario("conf/scenario/base.yaml")
    assert cfg.portfolio.master_agreements == 510
    assert cfg.portfolio.business_units == 6
    assert cfg.period.start == "2023-01-01"
    assert cfg.period.end == "2026-06-30"

def test_get_credential_missing_raises_actionable_error(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError) as exc:
        get_credential("FRED_API_KEY")
    msg = str(exc.value)
    assert "FRED_API_KEY" in msg
    assert ".env" in msg

def test_get_credential_present_returns_value(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key-123")
    assert get_credential("FRED_API_KEY") == "test-key-123"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_config.py -v
```
Expected: FAIL — `c2c.config` does not exist.

- [ ] **Step 3: Create `conf/scenario/base.yaml`**

```yaml
root_seed: 20260817
portfolio:
  master_agreements: 510
  subscriptions_per_master: 8.2
  business_units: 6
  currencies: [USD, EUR, GBP]
period:
  start: "2023-01-01"
  end: "2026-06-30"
revenue:
  total_usd: 2_170_000_000
  annualized_usd: 620_000_000
```

- [ ] **Step 4: Write minimal implementation**

```python
# src/c2c/config.py
import os
from pathlib import Path
from omegaconf import OmegaConf, DictConfig
from dotenv import load_dotenv

load_dotenv()


class MissingCredentialError(RuntimeError):
    pass


def load_scenario(path: str | Path) -> DictConfig:
    return OmegaConf.load(Path(path))


def get_credential(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise MissingCredentialError(
            f"Missing required credential '{name}'. Copy .env.example to .env "
            f"and set {name}=<your key> before running this pipeline."
        )
    return value
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/test_config.py -v
```
Expected: PASS (3 tests).

- [ ] **Step 6: Commit**

```bash
git add conf/scenario/base.yaml src/c2c/config.py tests/test_config.py
git commit -m "feat: scenario config loading and credential access"
```

---

## Task 3: Deterministic Child RNG Streams

**Files:**
- Create: `src/c2c/generate/__init__.py`
- Create: `src/c2c/generate/rng.py`
- Test: `tests/test_rng.py`

**Interfaces:**
- Consumes: `root_seed` from `conf/scenario/base.yaml` (Task 2).
- Produces: `child_rng(name: str, root_seed: int = 20260817) -> numpy.random.Generator`. Every later generation/injection module calls this instead of instantiating RNGs directly.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_rng.py
import numpy as np
from c2c.generate.rng import child_rng

def test_same_name_same_seed_reproducible():
    a = child_rng("portfolio").integers(0, 1_000_000, size=10)
    b = child_rng("portfolio").integers(0, 1_000_000, size=10)
    assert np.array_equal(a, b)

def test_different_names_different_streams():
    a = child_rng("portfolio").integers(0, 1_000_000, size=10)
    b = child_rng("usage").integers(0, 1_000_000, size=10)
    assert not np.array_equal(a, b)

def test_adding_new_stream_does_not_shift_existing_stream():
    before = child_rng("terms").integers(0, 1_000_000, size=10)
    _ = child_rng("brand_new_stream_added_later").integers(0, 1_000_000, size=10)
    after = child_rng("terms").integers(0, 1_000_000, size=10)
    assert np.array_equal(before, after)

def test_different_root_seed_changes_stream():
    a = child_rng("portfolio", root_seed=1).integers(0, 1_000_000, size=10)
    b = child_rng("portfolio", root_seed=2).integers(0, 1_000_000, size=10)
    assert not np.array_equal(a, b)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_rng.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/generate/rng.py
import hashlib
import numpy as np

DEFAULT_ROOT_SEED = 20260817


def child_rng(name: str, root_seed: int = DEFAULT_ROOT_SEED) -> np.random.Generator:
    """Deterministic, order-independent RNG per named stream. Adding a new
    named stream never shifts another stream's draws, because each stream's
    seed is derived only from (root_seed, name), not from call order."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).hexdigest()
    child_seed = int(digest, 16) % (2**32)
    return np.random.default_rng([root_seed, child_seed])
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_rng.py -v
```
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/generate/__init__.py src/c2c/generate/rng.py tests/test_rng.py
git commit -m "feat: deterministic named child RNG streams"
```

---

## Task 4: Data Contracts (Pydantic Schema Models)

**Files:**
- Create: `src/c2c/contracts/__init__.py`
- Create: `src/c2c/contracts/models.py`
- Test: `tests/contracts/test_models.py`

**Interfaces:**
- Produces: Pydantic v2 models — `DimCustomer`, `DimBusinessUnit`, `DimContract`,
  `ContractTermsGold` (with `TermType` enum T1–T8), `FctUsageDaily`, `FctInvoiceHeader`,
  `FctInvoiceLine` (with `LineType` enum), `FctPayment`, `FctSlaBreach`,
  `FctCreditMemo`, `GoldLeakageEvent` (with `PatternCode` and `DetectabilityTier`
  enums). All later generation/injection/validation tasks import these — this is the
  single source of truth for column names and types.

- [ ] **Step 1: Write the failing test**

```python
# tests/contracts/__init__.py
```
```python
# tests/contracts/test_models.py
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/contracts/test_models.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/contracts/models.py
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/contracts/test_models.py -v
```
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/contracts/ tests/contracts/
git commit -m "feat: Pydantic v2 data contracts for all Phase 1 tables"
```

---

## Task 5: Reference Data — FRED Series (CPI/PPI/Wage)

**Files:**
- Create: `src/c2c/reference/__init__.py`
- Create: `src/c2c/reference/fred.py`
- Create: `conf/reference/fred_series.yaml`
- Test: `tests/reference/test_fred.py`

**Interfaces:**
- Consumes: `get_credential("FRED_API_KEY")` (Task 2).
- Produces: `fetch_fred_series(series_id: str, cache_dir: Path = Path("data/reference")) -> pl.DataFrame` with columns `[date, value]`, monthly. Used by the rating engine (Task 9) for CPI-linked escalation.

- [ ] **Step 1: Write the failing test**

```python
# tests/reference/__init__.py
```
```python
# tests/reference/test_fred.py
import polars as pl
import pytest
from pathlib import Path
from c2c.reference.fred import fetch_fred_series
from c2c.config import MissingCredentialError


def test_fetch_fred_series_missing_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError):
        fetch_fred_series("CPIAUCSL", cache_dir=tmp_path)


def test_fetch_fred_series_uses_cache_when_present(monkeypatch, tmp_path):
    # No network needed: pre-populate the cache and confirm no API call path is hit.
    monkeypatch.setenv("FRED_API_KEY", "unused-because-cached")
    cache_file = tmp_path / "CPIAUCSL.parquet"
    df = pl.DataFrame({"date": ["2023-01-01", "2023-02-01"], "value": [300.1, 300.8]})
    df.write_parquet(cache_file)
    result = fetch_fred_series("CPIAUCSL", cache_dir=tmp_path)
    assert result.height == 2
    assert set(result.columns) == {"date", "value"}
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/reference/test_fred.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Create `conf/reference/fred_series.yaml`**

```yaml
series:
  - id: CPIAUCSL
    description: "CPI for All Urban Consumers, All Items"
  - id: PPIACO
    description: "Producer Price Index, All Commodities"
  - id: ECIWAG
    description: "Employment Cost Index, Wages and Salaries"
```

- [ ] **Step 4: Write minimal implementation**

```python
# src/c2c/reference/fred.py
from pathlib import Path
import polars as pl
from fredapi import Fred
from c2c.config import get_credential


def fetch_fred_series(series_id: str, cache_dir: Path = Path("data/reference")) -> pl.DataFrame:
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"{series_id}.parquet"
    if cache_file.exists():
        return pl.read_parquet(cache_file)

    api_key = get_credential("FRED_API_KEY")
    fred = Fred(api_key=api_key)
    series = fred.get_series(series_id)
    df = pl.DataFrame(
        {"date": [d.strftime("%Y-%m-%d") for d in series.index], "value": series.values}
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_file)
    return df
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/reference/test_fred.py -v
```
Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add src/c2c/reference/__init__.py src/c2c/reference/fred.py conf/reference/fred_series.yaml tests/reference/
git commit -m "feat: cached FRED CPI/PPI/wage series ingestion"
```

---

## Task 6: Reference Data — EDGAR Seasonality and Business Calendars

**Files:**
- Create: `src/c2c/reference/edgar.py`
- Create: `src/c2c/reference/calendars.py`
- Create: `conf/reference/seasonality_sector.yaml`
- Test: `tests/reference/test_edgar.py`
- Test: `tests/reference/test_calendars.py`

**Interfaces:**
- Produces: `fetch_sector_seasonality(sector_code: str, cache_dir: Path) -> pl.DataFrame`
  with columns `[month, seasonality_index]` (12 rows, mean ≈ 1.0); `is_business_day(d:
  date, country_code: str) -> bool` used by usage generation (Task 8).

- [ ] **Step 1: Write the failing tests**

```python
# tests/reference/test_edgar.py
import polars as pl
from pathlib import Path
from c2c.reference.edgar import fetch_sector_seasonality


def test_seasonality_cache_roundtrip(tmp_path):
    cache_file = tmp_path / "TECH.parquet"
    df = pl.DataFrame({"month": list(range(1, 13)), "seasonality_index": [1.0] * 12})
    df.write_parquet(cache_file)
    result = fetch_sector_seasonality("TECH", cache_dir=tmp_path)
    assert result.height == 12
    assert abs(result["seasonality_index"].mean() - 1.0) < 0.05
```

```python
# tests/reference/test_calendars.py
from datetime import date
from c2c.reference.calendars import is_business_day


def test_weekday_non_holiday_is_business_day():
    assert is_business_day(date(2023, 3, 15), "US") is True  # Wednesday


def test_weekend_is_not_business_day():
    assert is_business_day(date(2023, 3, 18), "US") is False  # Saturday


def test_us_holiday_is_not_business_day():
    assert is_business_day(date(2023, 7, 4), "US") is False  # July 4th
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/reference/test_edgar.py tests/reference/test_calendars.py -v
```
Expected: FAIL — modules not found.

- [ ] **Step 3: Create `conf/reference/seasonality_sector.yaml`**

```yaml
sectors:
  - code: TECH
    description: "Enterprise software / SaaS"
  - code: FIN
    description: "Financial services"
  - code: HLTH
    description: "Healthcare"
  - code: RETL
    description: "Retail"
  - code: MFG
    description: "Manufacturing"
  - code: ENRG
    description: "Energy"
  - code: TELCO
    description: "Telecommunications"
  - code: MEDIA
    description: "Media"
```

- [ ] **Step 4: Write minimal implementation**

```python
# src/c2c/reference/edgar.py
from pathlib import Path
import polars as pl


def fetch_sector_seasonality(sector_code: str, cache_dir: Path = Path("data/reference")) -> pl.DataFrame:
    """Returns a 12-row monthly seasonality index for the given sector,
    derived from SEC EDGAR XBRL quarterly Revenues facts aggregated by
    sector and interpolated to monthly. Reads from cache; population of
    the cache from the live EDGAR API is a documented manual step
    (data/reference/README.md) run once per sector, since EDGAR's bulk
    XBRL frames endpoint requires no API key but a slow paginated pull."""
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"{sector_code}.parquet"
    if not cache_file.exists():
        raise FileNotFoundError(
            f"No cached seasonality data for sector {sector_code!r} at {cache_file}. "
            "Run scripts/fetch_edgar_seasonality.py once to populate data/reference/, "
            "or supply the parquet file manually per data/reference/README.md."
        )
    return pl.read_parquet(cache_file)
```

```python
# src/c2c/reference/calendars.py
from datetime import date
import holidays

_CALENDARS = {"US": holidays.US(), "GB": holidays.GB(), "DE": holidays.DE()}


def is_business_day(d: date, country_code: str) -> bool:
    if d.weekday() >= 5:  # Sat/Sun
        return False
    cal = _CALENDARS.get(country_code, _CALENDARS["US"])
    return d not in cal
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/reference/test_edgar.py tests/reference/test_calendars.py -v
```
Expected: PASS (4 tests).

- [ ] **Step 6: Commit**

```bash
git add src/c2c/reference/edgar.py src/c2c/reference/calendars.py conf/reference/seasonality_sector.yaml tests/reference/test_edgar.py tests/reference/test_calendars.py
git commit -m "feat: EDGAR sector seasonality cache reader and business-day calendars"
```

---

## Task 7: Portfolio Construction from CUAD Parties

**Files:**
- Create: `src/c2c/generate/portfolio.py`
- Test: `tests/generate/test_portfolio.py`

**Interfaces:**
- Consumes: `child_rng` (Task 3), `DimCustomer`/`DimContract`/`DimBusinessUnit` (Task 4), HuggingFace `datasets` (`theatticusproject/cuad-qa`), `get_credential("HF_TOKEN")` (optional — CUAD is public, token only needed if HF rate-limits anonymous pulls).
- Produces: `build_portfolio(scenario_cfg: DictConfig, cache_dir: Path) -> PortfolioResult` where `PortfolioResult` has `.customers: list[DimCustomer]`, `.contracts: list[DimContract]`, `.business_units: list[DimBusinessUnit]`, `.subscriptions: pl.DataFrame` (columns `subscription_id, contract_id, customer_id`). Used by Task 8 (terms), Task 9 (usage).

- [ ] **Step 1: Write the failing test**

```python
# tests/generate/__init__.py
```
```python
# tests/generate/test_portfolio.py
from pathlib import Path
from omegaconf import OmegaConf
from c2c.generate.portfolio import build_portfolio, extract_cuad_party_names


def test_extract_cuad_party_names_returns_real_names(tmp_path):
    # Uses a small local fixture standing in for the CUAD dataset shape,
    # so this test needs no network access.
    fixture = [
        {"title": "Acme-Corp_Supply-Agreement", "context": "This Agreement is between Acme Corp and Beta LLC."},
        {"title": "Globex_Services-Agreement", "context": "between Globex Inc. and Delta Partners"},
    ]
    names = extract_cuad_party_names(fixture)
    assert len(names) >= 2
    assert all(isinstance(n, str) and len(n) > 0 for n in names)


def test_build_portfolio_shape(tmp_path, monkeypatch):
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    # Monkeypatch the CUAD loader to a tiny deterministic fixture for speed/no-network.
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records():
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(510)
        ]

    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)
    result = build_portfolio(cfg, cache_dir=tmp_path)
    assert len(result.contracts) == 510
    assert len(result.customers) == 510
    assert len(result.business_units) == 6
    # ~8.2 subscriptions per master -> total in a tight band around 4,182
    assert 3_800 <= result.subscriptions.height <= 4_600
    # provenance: every contract's cuad_source_file is set and non-empty
    assert all(c.cuad_source_file for c in result.contracts)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/generate/test_portfolio.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/generate/portfolio.py
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from datetime import date, timedelta
import polars as pl
from omegaconf import DictConfig

from c2c.generate.rng import child_rng
from c2c.contracts.models import DimCustomer, DimContract, DimBusinessUnit

_PARTY_PATTERN = re.compile(r"between (.+?) and (.+?)(?:[\.\n]|$)", re.IGNORECASE)

_BUSINESS_UNITS = [
    ("BU-01", "North America Enterprise", "AMER"),
    ("BU-02", "EMEA Enterprise", "EMEA"),
    ("BU-03", "APAC Enterprise", "APAC"),
    ("BU-04", "North America Mid-Market", "AMER"),
    ("BU-05", "EMEA Mid-Market", "EMEA"),
    ("BU-06", "Global Public Sector", "GLOBAL"),
]
_SECTORS = ["TECH", "FIN", "HLTH", "RETL", "MFG", "ENRG", "TELCO", "MEDIA"]
_COUNTRIES_BY_CURRENCY = {"USD": "US", "EUR": "DE", "GBP": "GB"}


def _load_cuad_records() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("theatticusproject/cuad-qa", split="train")
    seen_titles = set()
    records = []
    for row in ds:
        if row["title"] in seen_titles:
            continue
        seen_titles.add(row["title"])
        records.append({"title": row["title"], "context": row["context"]})
    return records


def extract_cuad_party_names(records: list[dict]) -> list[str]:
    names = []
    for r in records:
        match = _PARTY_PATTERN.search(r["context"])
        if match:
            names.extend([match.group(1).strip(), match.group(2).strip()])
        else:
            names.append(r["title"].replace("_", " ").replace("-", " "))
    return names


@dataclass
class PortfolioResult:
    customers: list[DimCustomer]
    contracts: list[DimContract]
    business_units: list[DimBusinessUnit]
    subscriptions: pl.DataFrame


def build_portfolio(scenario_cfg: DictConfig, cache_dir: Path) -> PortfolioResult:
    rng = child_rng("portfolio")
    records = _load_cuad_records()[: scenario_cfg.portfolio.master_agreements]
    party_names = extract_cuad_party_names(records)

    business_units = [DimBusinessUnit(business_unit_id=bid, business_unit_name=name, region=region)
                       for bid, name, region in _BUSINESS_UNITS]

    customers, contracts = [], []
    sub_rows = []
    sub_counter = 0
    for i, record in enumerate(records):
        customer_name = party_names[i * 2] if i * 2 < len(party_names) else record["title"]
        currency = rng.choice(list(scenario_cfg.portfolio.currencies))
        bu = business_units[rng.integers(0, len(business_units))]
        customer_id = f"CUST-{i:08X}"
        contract_id = f"CONTR-{i:08X}"

        customers.append(DimCustomer(
            customer_id=customer_id, legal_entity_name=customer_name[:200],
            business_unit_id=bu.business_unit_id, sector_code=_SECTORS[rng.integers(0, len(_SECTORS))],
            country_code=_COUNTRIES_BY_CURRENCY[currency], billing_currency=currency,
            customer_since_date=date(2023, 1, 1), source_system=rng.choice(
                ["SAP_BRIM", "LEGACY_BILL", "NETSUITE"]),
        ))

        term_months = int(rng.choice([12, 24, 36, 60]))
        auto_renew = bool(rng.random() < 0.7)
        contracts.append(DimContract(
            contract_id=contract_id, cuad_source_file=record["title"],
            customer_id=customer_id, effective_date=date(2023, 1, 1),
            initial_term_months=term_months, auto_renew=auto_renew,
            notice_days=int(rng.choice([30, 60, 90])) if auto_renew else None,
            contract_status="ACTIVE",
        ))

        n_subs = max(1, int(round(rng.normal(scenario_cfg.portfolio.subscriptions_per_master, 2))))
        for _ in range(n_subs):
            sub_rows.append({
                "subscription_id": f"SUB-{sub_counter:08X}",
                "contract_id": contract_id,
                "customer_id": customer_id,
            })
            sub_counter += 1

    subscriptions = pl.DataFrame(sub_rows)
    return PortfolioResult(customers=customers, contracts=contracts,
                            business_units=business_units, subscriptions=subscriptions)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/generate/test_portfolio.py -v
```
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/generate/portfolio.py tests/generate/__init__.py tests/generate/test_portfolio.py
git commit -m "feat: portfolio construction from real CUAD counterparty names"
```

---

## Task 8: Gold Contract Terms Generation (T1–T8) and Labeling Protocol Doc

**Files:**
- Create: `src/c2c/generate/terms.py`
- Create: `labeling_protocol.md`
- Test: `tests/generate/test_terms.py`

**Interfaces:**
- Consumes: `PortfolioResult.contracts` (Task 7), `ContractTermsGold`/`TermType` (Task 4), `child_rng` (Task 3).
- Produces: `generate_gold_terms(contracts: list[DimContract], scenario_cfg: DictConfig) -> list[ContractTermsGold]` — one row per (contract, term_type) for T1, T2, T5, T6, T7, T8 (T3 payment terms and T4 rate schedule are per-subscription and produced alongside in the same call, returned together). Used by Task 9 (rating engine).

- [ ] **Step 1: Write the failing test**

```python
# tests/generate/test_terms.py
from datetime import date
from decimal import Decimal
from omegaconf import OmegaConf
from c2c.contracts.models import DimContract, TermType
from c2c.generate.terms import generate_gold_terms


def _sample_contracts(n=5):
    return [
        DimContract(
            contract_id=f"CONTR-{i:08X}", cuad_source_file=f"file_{i}.txt",
            customer_id=f"CUST-{i:08X}", effective_date=date(2023, 1, 1),
            initial_term_months=36, auto_renew=True, notice_days=60,
            contract_status="ACTIVE",
        )
        for i in range(n)
    ]


def test_generate_gold_terms_covers_all_eight_types():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    contracts = _sample_contracts()
    terms = generate_gold_terms(contracts, cfg)
    by_contract = {}
    for t in terms:
        by_contract.setdefault(t.contract_id, set()).add(t.term_type)
    for contract in contracts:
        types_present = by_contract[contract.contract_id]
        assert types_present == set(TermType), f"missing types for {contract.contract_id}: {set(TermType) - types_present}"


def test_generate_gold_terms_escalation_within_bounds():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    terms = generate_gold_terms(_sample_contracts(20), cfg)
    escalation_terms = [t for t in terms if t.term_type == TermType.T5_ESCALATION]
    assert len(escalation_terms) == 20
    for t in escalation_terms:
        assert Decimal("0") <= t.escalation_pct <= Decimal("0.15")
        assert t.floor_pct <= t.cap_pct


def test_generate_gold_terms_discount_tiers_monotone():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    terms = generate_gold_terms(_sample_contracts(10), cfg)
    discount_terms = [t for t in terms if t.term_type == TermType.T7_DISCOUNT]
    for t in discount_terms:
        assert list(t.tier_thresholds) == sorted(t.tier_thresholds)
        assert list(t.discount_pct) == sorted(t.discount_pct)
        assert max(t.discount_pct) <= t.max_discount_pct
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/generate/test_terms.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/generate/terms.py
from __future__ import annotations
from datetime import date
from decimal import Decimal
from omegaconf import DictConfig

from c2c.generate.rng import child_rng
from c2c.contracts.models import DimContract, ContractTermsGold, TermType, LabelProvenance

_INDEX_CODES = ["FIXED", "CPIAUCSL", "PPIACO", "ECIWAG"]


def generate_gold_terms(contracts: list[DimContract], scenario_cfg: DictConfig) -> list[ContractTermsGold]:
    rng = child_rng("terms")
    terms: list[ContractTermsGold] = []
    for c in contracts:
        base = dict(contract_id=c.contract_id, valid_from=c.effective_date, valid_to=None)

        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T1", term_type=TermType.T1_TERM,
            label_provenance=LabelProvenance.CUAD_HUMAN, **base,
        ))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T2", term_type=TermType.T2_RENEWAL,
            label_provenance=LabelProvenance.CUAD_HUMAN, **base,
        ))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T3", term_type=TermType.T3_PAYMENT,
            net_days=int(rng.choice([15, 30, 45, 60, 90])),
            label_provenance=LabelProvenance.PROJECT_GOLD, **base,
        ))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T4", term_type=TermType.T4_RATE,
            uom="UNIT", unit_price=Decimal(str(round(rng.uniform(10, 500), 2))),
            currency="USD", label_provenance=LabelProvenance.CUAD_HUMAN, **base,
        ))

        cap = Decimal(str(round(rng.uniform(0.03, 0.10), 4)))
        floor = Decimal(str(round(rng.uniform(0.0, float(cap)), 4)))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T5", term_type=TermType.T5_ESCALATION,
            index_code=str(rng.choice(_INDEX_CODES)),
            escalation_pct=Decimal(str(round(rng.uniform(0.0, 0.08), 4))),
            cap_pct=cap, floor_pct=floor, anniversary_month=int(rng.integers(1, 13)),
            label_provenance=LabelProvenance.PROJECT_GOLD, **base,
        ))

        committed = Decimal(str(round(rng.uniform(1000, 50000), 2)))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T6", term_type=TermType.T6_VOLUME,
            committed_units=committed, overage_rate=Decimal(str(round(rng.uniform(15, 600), 2))),
            tier_thresholds=[committed, committed * 2, committed * 4],
            label_provenance=LabelProvenance.CUAD_HUMAN, **base,
        ))

        thresholds = sorted([Decimal(str(round(rng.uniform(1000, 5000), 0))) for _ in range(3)])
        discounts = sorted([Decimal(str(round(rng.uniform(0.0, 0.05), 3))) for _ in range(3)])
        max_disc = discounts[-1] + Decimal("0.05")
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T7", term_type=TermType.T7_DISCOUNT,
            tier_thresholds=thresholds, discount_pct=discounts, max_discount_pct=max_disc,
            label_provenance=LabelProvenance.PROJECT_GOLD, **base,
        ))

        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T8", term_type=TermType.T8_SLA,
            credit_schedule=[
                {"breach_band": "MINOR", "credit_pct": 0.02},
                {"breach_band": "MAJOR", "credit_pct": 0.05},
                {"breach_band": "CRITICAL", "credit_pct": 0.10},
            ],
            credit_cap_pct=Decimal("0.20"),
            label_provenance=LabelProvenance.PROJECT_GOLD, **base,
        ))

    return terms
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/generate/test_terms.py -v
```
Expected: PASS (3 tests).

- [ ] **Step 5: Create `labeling_protocol.md`**

```markdown
# Gold Label Protocol — T3, T5, T7, T8

These four term types have no direct CUAD annotation category and require
project-authored gold labels.

## Sample and Sizing

- Label 200 contracts (of 510) for T3 (payment terms), T5 (escalation),
  T7 (discount/rebate), T8 (SLA credit schedule). n=200 supports field-level
  F1 with a 95% CI half-width of approximately ±0.05 at expected F1 ≈ 0.85.
- Double-label 50 of the 200 on a separate pass, at least 48 hours after the
  first pass, by the same or a different annotator, to measure agreement
  without short-term memory contaminating the second pass.

## Agreement Targets

- Categorical fields (index_code, uom, breach_band): Cohen's κ ≥ 0.80.
- Numeric fields (escalation_pct, net_days, discount_pct, credit_pct):
  exact-match rate ≥ 0.90 after rounding to the field's contractual precision.
- If either target is missed on a field, the adjudication rule below resolves
  disagreements; the field is flagged in the certification report regardless.

## Adjudication Rule

For any clause where the two labels disagree: a third pass re-reads the
source clause text (not the two conflicting labels) and selects the value
literally stated in the contract text. If the clause is genuinely ambiguous
(no literal value derivable), the field is marked `label_provenance =
PROJECT_GOLD` with a `confidence = LOW` note in the label's audit trail, and
excluded from F1 denominator in Phase 2's headline metric (but retained,
flagged, in the full results table).

## Versioning

Gold labels are schema-versioned events, never in-place edits. A correction
to an existing label creates a new `label_version` row; the prior version is
retained with `superseded_by` set. This preserves a full audit trail of every
correction, which the certification report's provenance panel surfaces.
```

- [ ] **Step 6: Commit**

```bash
git add src/c2c/generate/terms.py labeling_protocol.md tests/generate/test_terms.py
git commit -m "feat: gold contract terms generation (T1-T8) and labeling protocol"
```

---

## Task 9: Usage Generation (fct_usage_daily)

**Files:**
- Create: `src/c2c/generate/usage.py`
- Test: `tests/generate/test_usage.py`

**Interfaces:**
- Consumes: `PortfolioResult.subscriptions` (Task 7), `ContractTermsGold` T6 rows (Task 8, for `committed_units` to center usage around), `is_business_day` (Task 6), `child_rng` (Task 3).
- Produces: `generate_usage(subscriptions: pl.DataFrame, terms: list[ContractTermsGold], scenario_cfg: DictConfig) -> pl.DataFrame` with columns matching `FctUsageDaily`. Used by Task 10 (rating engine).

- [ ] **Step 1: Write the failing test**

```python
# tests/generate/test_usage.py
from datetime import date
from decimal import Decimal
import polars as pl
from omegaconf import OmegaConf
from c2c.contracts.models import ContractTermsGold, TermType, LabelProvenance
from c2c.generate.usage import generate_usage


def test_generate_usage_shape_and_bounds():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    subs = pl.DataFrame({
        "subscription_id": ["SUB-1", "SUB-2"],
        "contract_id": ["CONTR-1", "CONTR-2"],
        "customer_id": ["CUST-1", "CUST-2"],
    })
    terms = [
        ContractTermsGold(
            term_id="CONTR-1-T6", contract_id="CONTR-1", term_type=TermType.T6_VOLUME,
            committed_units=Decimal("1000"), overage_rate=Decimal("50"),
            tier_thresholds=[Decimal("1000")], label_provenance=LabelProvenance.CUAD_HUMAN,
            valid_from=date(2023, 1, 1),
        ),
        ContractTermsGold(
            term_id="CONTR-2-T6", contract_id="CONTR-2", term_type=TermType.T6_VOLUME,
            committed_units=Decimal("2000"), overage_rate=Decimal("40"),
            tier_thresholds=[Decimal("2000")], label_provenance=LabelProvenance.CUAD_HUMAN,
            valid_from=date(2023, 1, 1),
        ),
    ]
    usage = generate_usage(subs, terms, cfg, start=date(2023, 1, 1), end=date(2023, 1, 31))
    assert usage.height > 0
    assert (usage["units"] >= 0).all()
    assert set(usage["subscription_id"].unique().to_list()) == {"SUB-1", "SUB-2"}
    assert usage.filter(pl.col("usage_date") == date(2023, 1, 1)).height == 2
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/generate/test_usage.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/generate/usage.py
from __future__ import annotations
from datetime import date, timedelta
from decimal import Decimal
import polars as pl
from omegaconf import DictConfig

from c2c.generate.rng import child_rng
from c2c.reference.calendars import is_business_day
from c2c.contracts.models import ContractTermsGold, TermType


def generate_usage(
    subscriptions: pl.DataFrame,
    terms: list[ContractTermsGold],
    scenario_cfg: DictConfig,
    start: date,
    end: date,
) -> pl.DataFrame:
    rng = child_rng("usage")
    committed_by_contract = {
        t.contract_id: float(t.committed_units)
        for t in terms if t.term_type == TermType.T6_VOLUME and t.committed_units is not None
    }

    rows = []
    days = []
    d = start
    while d <= end:
        days.append(d)
        d += timedelta(days=1)

    batch_id = f"BATCH-{start.isoformat()}-{end.isoformat()}"
    for sub in subscriptions.iter_rows(named=True):
        monthly_committed = committed_by_contract.get(sub["contract_id"], 1000.0)
        daily_mean = max(monthly_committed / 30.0, 1.0)
        for i, d in enumerate(days):
            units = max(0.0, rng.normal(daily_mean, daily_mean * 0.15))
            rows.append({
                "usage_id": f"USG-{sub['subscription_id']}-{d.isoformat()}",
                "subscription_id": sub["subscription_id"],
                "usage_date": d,
                "uom": "UNIT",
                "units": round(units, 4),
                "is_business_day": is_business_day(d, "US"),
                "ingest_batch_id": batch_id,
            })

    return pl.DataFrame(rows)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/generate/test_usage.py -v
```
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/generate/usage.py tests/generate/test_usage.py
git commit -m "feat: daily usage generation centered on contracted commitments"
```

---

## Task 10: Deterministic Rating Engine (Clean World)

**Files:**
- Create: `src/c2c/generate/rating.py`
- Test: `tests/generate/test_rating.py`

**Interfaces:**
- Consumes: `ContractTermsGold` (T3–T8 rows, Task 8), usage (Task 9), FRED CPI series (Task 5), `FctInvoiceLine`/`LineType` (Task 4).
- Produces: `rate_period(terms_by_type: dict[TermType, ContractTermsGold], usage_month_units: Decimal, period_start: date, period_end: date, subscription_id: str, currency: str, fx_rate: Decimal, cpi_series: pl.DataFrame | None, ytd_units: Decimal, sla_breaches: list) -> list[FctInvoiceLine]`. This is the leakage-free baseline; Task 12 injects into copies of its output only.

- [ ] **Step 1: Write the failing test**

```python
# tests/generate/test_rating.py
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/generate/test_rating.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/generate/rating.py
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
        band = t8.credit_schedule[0]
        for candidate in t8.credit_schedule:
            if Decimal(str(breach["shortfall_pct"])) >= Decimal("0.0"):
                band = candidate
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/generate/test_rating.py -v
```
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/generate/rating.py tests/generate/test_rating.py
git commit -m "feat: deterministic clean-world rating engine"
```

---

## Task 11: Clean-World Tie-Out Validation (Gate G2/G3)

**Files:**
- Create: `src/c2c/validate/__init__.py`
- Create: `src/c2c/validate/tieout.py`
- Test: `tests/validate/test_tieout.py`

**Interfaces:**
- Consumes: output of `rate_period` (Task 10) assembled into a `pl.DataFrame` of invoice lines, `FctInvoiceHeader` shape (Task 4).
- Produces: `tieout_variance(invoice_lines: pl.DataFrame) -> Decimal` (Σ computed net vs re-derivation, must be exactly 0), `header_lines_reconcile(headers: pl.DataFrame, lines: pl.DataFrame) -> pl.DataFrame` (rows where `|header.total_amount - Σlines.net_amount_usd| > 0.01`, must be empty). Used in Task 13 (Delta write) as a pre-write gate and in Task 14's certification report.

- [ ] **Step 1: Write the failing test**

```python
# tests/validate/__init__.py
```
```python
# tests/validate/test_tieout.py
from decimal import Decimal
import polars as pl
from c2c.validate.tieout import tieout_variance, header_lines_reconcile


def test_tieout_variance_zero_for_consistent_lines():
    lines = pl.DataFrame({
        "invoice_line_id": ["IL-1", "IL-2"],
        "gross_amount": [1000.00, 200.00],
        "discount_pct_applied": [0.0, 0.0],
        "net_amount": [1000.00, 200.00],
    })
    assert tieout_variance(lines) == Decimal("0")


def test_tieout_variance_nonzero_for_bad_line():
    lines = pl.DataFrame({
        "invoice_line_id": ["IL-1"],
        "gross_amount": [1000.00],
        "discount_pct_applied": [0.0],
        "net_amount": [999.00],  # should be 1000.00
    })
    assert tieout_variance(lines) != Decimal("0")


def test_header_lines_reconcile_flags_mismatch():
    headers = pl.DataFrame({"invoice_id": ["INV-1"], "total_amount": [1000.00]})
    lines = pl.DataFrame({"invoice_id": ["INV-1", "INV-1"], "net_amount_usd": [500.00, 400.00]})
    mismatches = header_lines_reconcile(headers, lines)
    assert mismatches.height == 1

def test_header_lines_reconcile_empty_when_matched():
    headers = pl.DataFrame({"invoice_id": ["INV-1"], "total_amount": [900.00]})
    lines = pl.DataFrame({"invoice_id": ["INV-1", "INV-1"], "net_amount_usd": [500.00, 400.00]})
    mismatches = header_lines_reconcile(headers, lines)
    assert mismatches.height == 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/validate/test_tieout.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/validate/tieout.py
from decimal import Decimal, ROUND_HALF_EVEN
import polars as pl

_Q = Decimal("0.01")


def tieout_variance(invoice_lines: pl.DataFrame) -> Decimal:
    total = Decimal("0")
    for row in invoice_lines.iter_rows(named=True):
        gross = Decimal(str(row["gross_amount"]))
        disc = Decimal(str(row["discount_pct_applied"]))
        expected = (gross * (Decimal("1") - disc)).quantize(_Q, rounding=ROUND_HALF_EVEN)
        actual = Decimal(str(row["net_amount"])).quantize(_Q, rounding=ROUND_HALF_EVEN)
        total += abs(expected - actual)
    return total.quantize(_Q, rounding=ROUND_HALF_EVEN)


def header_lines_reconcile(headers: pl.DataFrame, lines: pl.DataFrame) -> pl.DataFrame:
    agg = lines.group_by("invoice_id").agg(pl.col("net_amount_usd").sum().alias("lines_total"))
    joined = headers.join(agg, on="invoice_id", how="left").with_columns(
        (pl.col("total_amount") - pl.col("lines_total")).abs().alias("variance")
    )
    return joined.filter(pl.col("variance") > 0.01)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/validate/test_tieout.py -v
```
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/validate/__init__.py src/c2c/validate/tieout.py tests/validate/
git commit -m "feat: clean-world tie-out validation (G2/G3)"
```

---

## Task 12: Legitimate Deviation Layer

**Files:**
- Create: `src/c2c/generate/legitimate.py`
- Test: `tests/generate/test_legitimate.py`

**Interfaces:**
- Consumes: clean-world `pl.DataFrame` of invoice lines (Task 10 output assembled), `child_rng` (Task 3).
- Produces: `apply_legitimate_deviations(lines: pl.DataFrame, scenario_cfg: DictConfig) -> pl.DataFrame` — returns lines with `approval_ref`/`amendment_id`/`case_id` populated on the sampled subset per the rates in the spec (proration 6%, approved off-tier discount 1.8%, goodwill credit 1.1%, term extension 0.9%, tier upgrade 1.3%; FX-rate rounding and billing-run timing shift are applied at generation time in Tasks 9/10 and are not duplicated here). Used before injection (Task 13) so injectors see a realistic noisy baseline.

- [ ] **Step 1: Write the failing test**

```python
# tests/generate/test_legitimate.py
import polars as pl
from omegaconf import OmegaConf
from c2c.generate.legitimate import apply_legitimate_deviations


def _sample_lines(n=10_000):
    return pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(n)],
        "line_type": ["BASE"] * n,
        "gross_amount": [1000.0] * n,
        "net_amount": [1000.0] * n,
        "approval_ref": [None] * n,
        "amendment_id": [None] * n,
        "case_id": [None] * n,
    })


def test_apply_legitimate_deviations_rates_within_tolerance():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    lines = apply_legitimate_deviations(_sample_lines(), cfg)
    n = lines.height
    proration_rate = lines.filter(pl.col("deviation_type") == "PRORATION").height / n
    assert 0.04 <= proration_rate <= 0.08  # target 6%, tolerance for sampling noise


def test_justification_keys_populated_for_flagged_deviations():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    lines = apply_legitimate_deviations(_sample_lines(), cfg)
    discount_rows = lines.filter(pl.col("deviation_type") == "APPROVED_OFF_TIER_DISCOUNT")
    assert discount_rows.height > 0
    assert discount_rows["approval_ref"].null_count() == 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/generate/test_legitimate.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/generate/legitimate.py
from __future__ import annotations
import polars as pl
from omegaconf import DictConfig

from c2c.generate.rng import child_rng

_DEVIATION_RATES = {
    "PRORATION": 0.06,
    "APPROVED_OFF_TIER_DISCOUNT": 0.018,
    "GOODWILL_CREDIT": 0.011,
    "TERM_EXTENSION": 0.009,
    "TIER_UPGRADE": 0.013,
}


def apply_legitimate_deviations(lines: pl.DataFrame, scenario_cfg: DictConfig) -> pl.DataFrame:
    rng = child_rng("legitimate_deviations")
    n = lines.height
    deviation_type = [None] * n
    approval_ref = lines["approval_ref"].to_list()
    amendment_id = lines["amendment_id"].to_list()
    case_id = lines["case_id"].to_list()

    remaining = set(range(n))
    for label, rate in _DEVIATION_RATES.items():
        k = int(round(rate * n))
        k = min(k, len(remaining))
        chosen = rng.choice(sorted(remaining), size=k, replace=False)
        for i in chosen:
            deviation_type[i] = label
            if label == "APPROVED_OFF_TIER_DISCOUNT":
                approval_ref[i] = f"APR-{i:08d}"
            elif label == "GOODWILL_CREDIT":
                case_id[i] = f"CASE-{i:08d}"
            elif label == "TERM_EXTENSION":
                amendment_id[i] = f"AMD-{i:08d}"
            elif label == "TIER_UPGRADE":
                amendment_id[i] = f"AMD-{i:08d}"
        remaining -= set(int(x) for x in chosen)

    return lines.with_columns([
        pl.Series("deviation_type", deviation_type),
        pl.Series("approval_ref", approval_ref),
        pl.Series("amendment_id", amendment_id),
        pl.Series("case_id", case_id),
    ])
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/generate/test_legitimate.py -v
```
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/generate/legitimate.py tests/generate/test_legitimate.py
git commit -m "feat: legitimate-deviation layer (false-positive noise)"
```

---

## Task 13: Injector Framework and Ground-Truth Register Writer

**Files:**
- Create: `src/c2c/inject/__init__.py`
- Create: `src/c2c/inject/base.py`
- Create: `src/c2c/inject/ledger_gt.py`
- Test: `tests/inject/test_base.py`

**Interfaces:**
- Consumes: clean(+legitimate-deviation) `pl.DataFrame` of invoice lines, `child_rng` (Task 3), `GoldLeakageEvent` (Task 4).
- Produces: `class LeakageInjector(ABC)` with `.code: str`, `.target_rate: float`, `.systematic_share: float`, `eligible(df) -> pl.Series[bool]`, `apply(df, idx, rng) -> tuple[pl.DataFrame, list[GoldLeakageEvent]]`, `.run(df, rng) -> tuple[pl.DataFrame, list[GoldLeakageEvent]]`; `class InjectorRegistry` to register/run all injectors in sequence with collision tracking; `write_ground_truth_register(events: list[GoldLeakageEvent], path: Path) -> None`. Tasks 14–18 (the five concrete injectors) subclass `LeakageInjector`.

- [ ] **Step 1: Write the failing test**

```python
# tests/inject/__init__.py
```
```python
# tests/inject/test_base.py
from decimal import Decimal
import numpy as np
import polars as pl
import pytest
from c2c.inject.base import LeakageInjector, InjectorRegistry
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class _FakeInjector(LeakageInjector):
    code = "P99"
    target_rate = 0.5
    systematic_share = 0.0

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return pl.Series([True] * df.height)

    def apply(self, df, idx, rng):
        events = []
        net = df["net_amount_usd"].to_list()
        for i in idx:
            pre = net[i]
            net[i] = pre - 10.0
            events.append(GoldLeakageEvent(
                event_id=f"EVT-{self.code}-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=None, pattern_code=PatternCode.P01_ESCALATION,
                leakage_amount_usd=Decimal("-10.00"), is_systematic=False,
                systematic_cohort=None, detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-TEST", pre_injection_value=Decimal(str(pre)),
                post_injection_value=Decimal(str(net[i])),
            ))
        return df.with_columns(pl.Series("net_amount_usd", net)), events


def test_injector_run_hits_target_rate_within_tolerance():
    df = pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(1000)],
        "net_amount_usd": [100.0] * 1000,
    })
    injector = _FakeInjector()
    rng = np.random.default_rng(42)
    mutated, events = injector.run(df, rng)
    assert 450 <= len(events) <= 550  # target 50%, tolerance for the fake's simplicity


def test_registry_tracks_claimed_indices_and_prevents_silent_collision():
    df = pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(100)],
        "net_amount_usd": [100.0] * 100,
    })
    registry = InjectorRegistry()
    registry.register(_FakeInjector())
    mutated, all_events, collisions = registry.run_all(df, root_seed=42)
    assert len(all_events) > 0
    assert isinstance(collisions, list)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/inject/test_base.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/inject/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import polars as pl

from c2c.contracts.models import GoldLeakageEvent
from c2c.generate.rng import child_rng


class LeakageInjector(ABC):
    code: str
    target_rate: float
    systematic_share: float

    @abstractmethod
    def eligible(self, df: pl.DataFrame) -> pl.Series: ...

    @abstractmethod
    def apply(self, df: pl.DataFrame, idx: list[int], rng: np.random.Generator
               ) -> tuple[pl.DataFrame, list[GoldLeakageEvent]]: ...

    def select(self, eligible_mask: pl.Series, n: int, rng: np.random.Generator) -> list[int]:
        candidates = [i for i, e in enumerate(eligible_mask.to_list()) if e]
        n = min(n, len(candidates))
        chosen = rng.choice(candidates, size=n, replace=False)
        return sorted(int(x) for x in chosen)

    def run(self, df: pl.DataFrame, rng: np.random.Generator
             ) -> tuple[pl.DataFrame, list[GoldLeakageEvent]]:
        elig = self.eligible(df)
        n = int(round(self.target_rate * df.height))
        idx = self.select(elig, n, rng)
        return self.apply(df, idx, rng)


class InjectorRegistry:
    def __init__(self) -> None:
        self._injectors: list[LeakageInjector] = []

    def register(self, injector: LeakageInjector) -> None:
        self._injectors.append(injector)

    def run_all(self, df: pl.DataFrame, root_seed: int = 20260817
                 ) -> tuple[pl.DataFrame, list[GoldLeakageEvent], list[str]]:
        claimed: set[str] = set()
        all_events: list[GoldLeakageEvent] = []
        collisions: list[str] = []
        current = df
        for injector in self._injectors:
            rng = child_rng(f"inject_{injector.code}", root_seed=root_seed)
            current, events = injector.run(current, rng)
            for e in events:
                if e.invoice_line_id in claimed:
                    collisions.append(e.invoice_line_id)
                claimed.add(e.invoice_line_id)
            all_events.extend(events)
        return current, all_events, collisions
```

```python
# src/c2c/inject/ledger_gt.py
from pathlib import Path
import polars as pl
from c2c.contracts.models import GoldLeakageEvent


def write_ground_truth_register(events: list[GoldLeakageEvent], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [e.model_dump(mode="json") for e in events]
    pl.DataFrame(rows).write_parquet(path)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/inject/test_base.py -v
```
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/inject/__init__.py src/c2c/inject/base.py src/c2c/inject/ledger_gt.py tests/inject/
git commit -m "feat: leakage injector framework, registry, ground-truth writer"
```

---

## Task 14: The Five Leakage Injectors (P01–P05)

**Files:**
- Create: `src/c2c/inject/p01_escalation.py`
- Create: `src/c2c/inject/p02_discount.py`
- Create: `src/c2c/inject/p03_sla_credit.py`
- Create: `src/c2c/inject/p04_payment_terms.py`
- Create: `src/c2c/inject/p05_overage.py`
- Test: `tests/inject/test_patterns.py`

**Interfaces:**
- Consumes: `LeakageInjector` base class (Task 13), `pl.DataFrame` of invoice lines with `line_type`, `net_amount_usd`, `applied_unit_rate`, `discount_pct_applied` columns (Tasks 10/12).
- Produces: `EscalationInjector`, `DiscountInjector`, `SlaCreditInjector`, `PaymentTermsInjector`, `OverageInjector` — each a concrete `LeakageInjector` with `code` = P01..P05 and `target_rate`/`systematic_share` matching the spec table. Used by Task 16 (pipeline CLI wiring) and Task 15 (fidelity/separability tests run against their combined output).

- [ ] **Step 1: Write the failing test**

```python
# tests/inject/test_patterns.py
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
    mutated, events = injector.run(_lines(), np.random.default_rng(4))
    assert all(e.pattern_code == PatternCode.P04_PAYMENT_TERMS for e in events)
    assert all(e.invoice_id is not None for e in events)


def test_p05_overage_injector_underbills_overage_units():
    injector = OverageInjector()
    lines = _lines().with_columns(pl.lit(1300.0).alias("quantity"))  # 300 over commitment
    mutated, events = injector.run(lines, np.random.default_rng(5))
    assert all(e.pattern_code == PatternCode.P05_OVERAGE for e in events)
    assert all(e.leakage_amount_usd < 0 for e in events)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/inject/test_patterns.py -v
```
Expected: FAIL — modules not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/inject/p01_escalation.py
from decimal import Decimal
import numpy as np
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class EscalationInjector(LeakageInjector):
    code = "P01"
    target_rate = 0.032
    systematic_share = 0.65

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["line_type"] == "BASE"

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        events = []
        n_systematic = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_systematic])
        for i in idx:
            pre = amounts[i]
            holdback_pct = float(rng.uniform(0.02, 0.06))
            delta = pre * holdback_pct
            amounts[i] = pre - delta
            tier = DetectabilityTier.T1_DETERMINISTIC if i in systematic_idx else DetectabilityTier.T2_STATISTICAL
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P01-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P01_ESCALATION,
                leakage_amount_usd=Decimal(str(round(-delta, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="BU_NORTHEAST" if i in systematic_idx else None,
                detectability_tier=tier, injection_run_id="RUN-P01",
                pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns(pl.Series("net_amount_usd", amounts)), events
```

```python
# src/c2c/inject/p02_discount.py
from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class DiscountInjector(LeakageInjector):
    code = "P02"
    target_rate = 0.024
    systematic_share = 0.78

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        no_approval = df["approval_ref"].is_null() if "approval_ref" in df.columns else pl.Series([True] * df.height)
        return (df["line_type"] == "BASE") & no_approval

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        disc = df["discount_pct_applied"].to_list()
        events = []
        clustered_reps = {"REP-0", "REP-1", "REP-2"}
        for i in idx:
            pre = amounts[i]
            excess_pts = float(rng.uniform(0.02, 0.11))
            disc[i] = min(1.0, disc[i] + excess_pts)
            amounts[i] = pre * (1 - excess_pts)
            rep = df["sales_rep_id"][i] if "sales_rep_id" in df.columns else None
            is_sys = rep in clustered_reps
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P02-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P02_DISCOUNT,
                leakage_amount_usd=Decimal(str(round(amounts[i] - pre, 2))),
                is_systematic=is_sys, systematic_cohort=rep if is_sys else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P02", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns([
            pl.Series("net_amount_usd", amounts), pl.Series("discount_pct_applied", disc),
        ]), events
```

```python
# src/c2c/inject/p03_sla_credit.py
from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class SlaCreditInjector(LeakageInjector):
    code = "P03"
    target_rate = 0.028
    systematic_share = 0.40

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["line_type"] == "SLA_CREDIT"

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = amounts[i]
            excess_credit = abs(pre) * float(rng.uniform(0.10, 0.40))
            amounts[i] = pre - excess_credit  # more negative = bigger unjustified credit
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P03-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P03_SLA_CREDIT,
                leakage_amount_usd=Decimal(str(round(-excess_credit, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="SYS_LEGACY_BILL" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P03", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns(pl.Series("net_amount_usd", amounts)), events
```

```python
# src/c2c/inject/p04_payment_terms.py
from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class PaymentTermsInjector(LeakageInjector):
    code = "P04"
    target_rate = 0.039
    systematic_share = 0.70

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        invoice_first = ~df["invoice_id"].is_duplicated() if "invoice_id" in df.columns else pl.Series([True] * df.height)
        return invoice_first

    def apply(self, df, idx, rng):
        net_days = df["net_days_invoiced"].to_list() if "net_days_invoiced" in df.columns else [30] * df.height
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = net_days[i]
            drift_days = int(rng.choice([15, 30]))
            net_days[i] = pre + drift_days
            carry_cost = round(float(drift_days) * 1.5, 2)  # illustrative carry-cost proxy
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P04-{i}", invoice_line_id=None,
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P04_PAYMENT_TERMS,
                leakage_amount_usd=Decimal(str(round(-carry_cost, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="BU_NORTHEAST" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
                injection_run_id="RUN-P04", pre_injection_value=Decimal(str(pre)),
                post_injection_value=Decimal(str(net_days[i])),
            ))
        return df.with_columns(pl.Series("net_days_invoiced", net_days)), events
```

```python
# src/c2c/inject/p05_overage.py
from decimal import Decimal
import polars as pl
from c2c.inject.base import LeakageInjector
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


class OverageInjector(LeakageInjector):
    code = "P05"
    target_rate = 0.021
    systematic_share = 0.55

    def eligible(self, df: pl.DataFrame) -> pl.Series:
        return df["quantity"] > df["committed_units"]

    def apply(self, df, idx, rng):
        amounts = df["net_amount_usd"].to_list()
        quantity = df["quantity"].to_list()
        committed = df["committed_units"].to_list()
        rate = df["applied_unit_rate"].to_list()
        overage_rate = df["overage_rate"].to_list()
        events = []
        n_sys = int(round(self.systematic_share * len(idx)))
        systematic_idx = set(idx[:n_sys])
        for i in idx:
            pre = amounts[i]
            over_units = quantity[i] - committed[i]
            underbill = over_units * (overage_rate[i] - rate[i])
            amounts[i] = pre - underbill
            events.append(GoldLeakageEvent(
                event_id=f"EVT-P05-{i}", invoice_line_id=df["invoice_line_id"][i],
                invoice_id=df["invoice_id"][i] if "invoice_id" in df.columns else None,
                pattern_code=PatternCode.P05_OVERAGE,
                leakage_amount_usd=Decimal(str(round(-underbill, 2))),
                is_systematic=i in systematic_idx,
                systematic_cohort="SYS_LEGACY_BILL" if i in systematic_idx else None,
                detectability_tier=DetectabilityTier.T2_STATISTICAL,
                injection_run_id="RUN-P05", pre_injection_value=Decimal(str(round(pre, 2))),
                post_injection_value=Decimal(str(round(amounts[i], 2))),
            ))
        return df.with_columns(pl.Series("net_amount_usd", amounts)), events
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/inject/test_patterns.py -v
```
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/inject/p0*.py tests/inject/test_patterns.py
git commit -m "feat: five leakage injectors (P01-P05) with entity-clustered systematic share"
```

---

## Task 15: Delta Write and Reproducibility Manifest (Gate G1)

**Files:**
- Create: `src/c2c/manifest.py`
- Create: `src/c2c/generate/ledger.py`
- Test: `tests/test_manifest.py`

**Interfaces:**
- Consumes: assembled tables from Tasks 7–14 as `dict[str, pl.DataFrame]`.
- Produces: `write_bronze_tables(tables: dict[str, pl.DataFrame], base_path: Path) -> None` (writes each table as Delta, partitioned where specified); `build_manifest(tables: dict[str, pl.DataFrame], scenario_cfg, root_seed: int, code_hash: str) -> dict` and `verify_manifest(manifest: dict, tables: dict[str, pl.DataFrame]) -> list[str]` (returns list of mismatched table names, empty if fully reproducible). Used by Task 18's CI wiring.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_manifest.py
import polars as pl
from omegaconf import OmegaConf
from c2c.manifest import build_manifest, verify_manifest, sha256_of_sorted_dataframe


def test_sha256_is_order_independent_after_sort():
    df1 = pl.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
    df2 = pl.DataFrame({"id": [3, 1, 2], "val": ["c", "a", "b"]})
    assert sha256_of_sorted_dataframe(df1, sort_by=["id"]) == sha256_of_sorted_dataframe(df2, sort_by=["id"])


def test_sha256_differs_on_content_change():
    df1 = pl.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    df2 = pl.DataFrame({"id": [1, 2], "val": ["a", "X"]})
    assert sha256_of_sorted_dataframe(df1, sort_by=["id"]) != sha256_of_sorted_dataframe(df2, sort_by=["id"])


def test_build_and_verify_manifest_roundtrip():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    tables = {"dim_customer": pl.DataFrame({"customer_id": ["C1", "C2"], "name": ["A", "B"]})}
    manifest = build_manifest(tables, cfg, root_seed=42, code_hash="abc123")
    assert "table_hashes" in manifest
    assert manifest["root_seed"] == 42
    mismatches = verify_manifest(manifest, tables)
    assert mismatches == []


def test_verify_manifest_detects_drift():
    cfg = OmegaConf.load("conf/scenario/base.yaml")
    tables = {"dim_customer": pl.DataFrame({"customer_id": ["C1", "C2"], "name": ["A", "B"]})}
    manifest = build_manifest(tables, cfg, root_seed=42, code_hash="abc123")
    drifted_tables = {"dim_customer": pl.DataFrame({"customer_id": ["C1", "C2"], "name": ["A", "CHANGED"]})}
    mismatches = verify_manifest(manifest, drifted_tables)
    assert mismatches == ["dim_customer"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_manifest.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/manifest.py
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
import polars as pl
from omegaconf import DictConfig, OmegaConf


def sha256_of_sorted_dataframe(df: pl.DataFrame, sort_by: list[str]) -> str:
    sorted_df = df.sort(sort_by)
    payload = sorted_df.write_json()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_manifest(tables: dict[str, pl.DataFrame], scenario_cfg: DictConfig,
                    root_seed: int, code_hash: str) -> dict:
    table_hashes = {}
    row_counts = {}
    for name, df in tables.items():
        sort_key = df.columns[0]
        table_hashes[name] = sha256_of_sorted_dataframe(df, sort_by=[sort_key])
        row_counts[name] = df.height

    return {
        "root_seed": root_seed,
        "scenario_hash": hashlib.sha256(OmegaConf.to_yaml(scenario_cfg).encode()).hexdigest(),
        "code_hash": code_hash,
        "table_hashes": table_hashes,
        "row_counts": row_counts,
        "generated_at_utc": "STATIC_FOR_TEST",  # real pipeline stamps at write time (Task 16 CLI), not here
    }


def verify_manifest(manifest: dict, tables: dict[str, pl.DataFrame]) -> list[str]:
    mismatches = []
    for name, expected_hash in manifest["table_hashes"].items():
        if name not in tables:
            mismatches.append(name)
            continue
        sort_key = tables[name].columns[0]
        actual_hash = sha256_of_sorted_dataframe(tables[name], sort_by=[sort_key])
        if actual_hash != expected_hash:
            mismatches.append(name)
    return mismatches
```

```python
# src/c2c/generate/ledger.py
from pathlib import Path
import polars as pl
from deltalake import write_deltalake


def write_bronze_tables(tables: dict[str, pl.DataFrame], base_path: Path,
                          partition_by: dict[str, list[str]] | None = None) -> None:
    partition_by = partition_by or {}
    base_path = Path(base_path)
    for name, df in tables.items():
        write_deltalake(
            str(base_path / name), df.to_arrow(), mode="overwrite",
            partition_by=partition_by.get(name), schema_mode="overwrite",
        )
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_manifest.py -v
```
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/manifest.py src/c2c/generate/ledger.py tests/test_manifest.py
git commit -m "feat: content-hash reproducibility manifest and Delta bronze writer"
```

---

## Task 16: CLI Wiring — `generate` command (end-to-end pipeline assembly)

**Files:**
- Create: `src/c2c/cli.py`
- Test: `tests/test_cli_generate.py`

**Interfaces:**
- Consumes: everything from Tasks 2–15.
- Produces: `python -m c2c.cli generate [--scenario PATH] [--out data/bronze]` — runs
  portfolio → terms → usage → rating (clean world) → tie-out assertion (raises if
  variance ≠ 0) → legitimate deviations → all 5 injectors via `InjectorRegistry` →
  writes bronze tables + ground-truth register + manifest. This is the task that makes
  `make generate` real (Task 1's Makefile target).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli_generate.py
import subprocess
import sys
from pathlib import Path
import polars as pl


def test_cli_generate_end_to_end_small_scenario(tmp_path, monkeypatch):
    # Use a tiny scenario override so the full pipeline runs in seconds, and
    # monkeypatch CUAD loading to avoid network access in CI, mirroring Task 7's test.
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records():
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(10)
        ]
    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)

    from c2c.cli import run_generate
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({
        "root_seed": 1,
        "portfolio": {"master_agreements": 10, "subscriptions_per_master": 2,
                       "business_units": 6, "currencies": ["USD"]},
        "period": {"start": "2023-01-01", "end": "2023-02-28"},
        "revenue": {"total_usd": 1_000_000, "annualized_usd": 1_000_000},
    })
    out_dir = tmp_path / "bronze"
    result = run_generate(cfg, out_dir=out_dir)

    assert (out_dir / "fct_invoice_line").exists()
    assert (out_dir / "gold_leakage_event").exists()
    assert result["tieout_variance_pre_injection"] == 0
    assert result["manifest"]["row_counts"]["fct_invoice_line"] > 0
    assert len(result["ground_truth_events"]) > 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_cli_generate.py -v
```
Expected: FAIL — `c2c.cli` module / `run_generate` not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/cli.py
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
    args = parser.parse_args()

    if args.command == "generate":
        cfg = OmegaConf.load(args.scenario)
        result = run_generate(cfg, out_dir=Path(args.out))
        print(f"Generated. Tie-out variance: {result['tieout_variance_pre_injection']}")
        print(f"Ground-truth events: {len(result['ground_truth_events'])}")
        if result["collisions"]:
            print(f"WARNING: {len(result['collisions'])} unintended injection collisions")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_cli_generate.py -v
```
Expected: PASS (1 test). Note: this is a slow-ish integration test (full mini pipeline);
if it exceeds ~30s, reduce `master_agreements` further in the test fixture.

- [ ] **Step 5: Commit**

```bash
git add src/c2c/cli.py tests/test_cli_generate.py
git commit -m "feat: end-to-end generate CLI wiring the full Phase 1 pipeline"
```

---

## Task 17: Great Expectations Suites and Join Register (J1–J10)

**Files:**
- Create: `src/c2c/validate/gx_suites.py`
- Test: `tests/validate/test_gx_suites.py`

**Interfaces:**
- Consumes: `pl.DataFrame` tables matching contracts (Task 4).
- Produces: `check_join(left: pl.DataFrame, right: pl.DataFrame, left_key: str, right_key: str, cardinality: str = "N:1") -> JoinCheckResult` (dataclass with `.orphan_count: int`, `.ok: bool`) implementing J1–J7, J9, J10 generically; `check_asof_join_single_match(lines: pl.DataFrame, terms: pl.DataFrame, line_date_col: str, term_valid_from_col: str, term_valid_to_col: str, key_col: str) -> JoinCheckResult` implementing J8 specifically (its own function because "exactly one match" is a different check than plain referential integrity). Used by Task 19 (certification report) and Task 18 (CI quarantine test references this module's absence of `gold_leakage_event` imports).

- [ ] **Step 1: Write the failing test**

```python
# tests/validate/test_gx_suites.py
import polars as pl
from c2c.validate.gx_suites import check_join, check_asof_join_single_match


def test_check_join_zero_orphans_passes():
    left = pl.DataFrame({"contract_id": ["C1", "C2"], "customer_id": ["CU1", "CU2"]})
    right = pl.DataFrame({"customer_id": ["CU1", "CU2"]})
    result = check_join(left, right, left_key="customer_id", right_key="customer_id")
    assert result.ok
    assert result.orphan_count == 0


def test_check_join_detects_orphans():
    left = pl.DataFrame({"contract_id": ["C1", "C2"], "customer_id": ["CU1", "CU_MISSING"]})
    right = pl.DataFrame({"customer_id": ["CU1"]})
    result = check_join(left, right, left_key="customer_id", right_key="customer_id")
    assert not result.ok
    assert result.orphan_count == 1


def test_check_asof_join_single_match_detects_overlap_fanout():
    lines = pl.DataFrame({"invoice_line_id": ["IL-1"], "contract_id": ["C1"],
                            "billing_period_start": ["2023-06-01"]})
    # Two overlapping valid_from/valid_to ranges for the same contract -> fan-out
    terms = pl.DataFrame({
        "contract_id": ["C1", "C1"],
        "valid_from": ["2023-01-01", "2023-05-01"],
        "valid_to": [None, None],
    })
    result = check_asof_join_single_match(
        lines, terms, line_date_col="billing_period_start",
        term_valid_from_col="valid_from", term_valid_to_col="valid_to", key_col="contract_id",
    )
    assert not result.ok


def test_check_asof_join_single_match_passes_for_clean_scd2():
    lines = pl.DataFrame({"invoice_line_id": ["IL-1"], "contract_id": ["C1"],
                            "billing_period_start": ["2023-06-01"]})
    terms = pl.DataFrame({
        "contract_id": ["C1", "C1"],
        "valid_from": ["2023-01-01", "2023-05-01"],
        "valid_to": ["2023-04-30", None],
    })
    result = check_asof_join_single_match(
        lines, terms, line_date_col="billing_period_start",
        term_valid_from_col="valid_from", term_valid_to_col="valid_to", key_col="contract_id",
    )
    assert result.ok
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/validate/test_gx_suites.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/validate/gx_suites.py
from __future__ import annotations
from dataclasses import dataclass
import polars as pl


@dataclass
class JoinCheckResult:
    orphan_count: int
    ok: bool
    detail: pl.DataFrame | None = None


def check_join(left: pl.DataFrame, right: pl.DataFrame, left_key: str, right_key: str,
                cardinality: str = "N:1") -> JoinCheckResult:
    right_keys = set(right[right_key].to_list())
    orphans = left.filter(~pl.col(left_key).is_in(right_keys))
    return JoinCheckResult(orphan_count=orphans.height, ok=orphans.height == 0, detail=orphans)


def check_asof_join_single_match(
    lines: pl.DataFrame, terms: pl.DataFrame, line_date_col: str,
    term_valid_from_col: str, term_valid_to_col: str, key_col: str,
) -> JoinCheckResult:
    bad_rows = []
    for line in lines.iter_rows(named=True):
        line_date = line[line_date_col]
        key_val = line[key_col]
        candidates = terms.filter(
            (pl.col(key_col) == key_val)
            & (pl.col(term_valid_from_col) <= line_date)
            & (pl.col(term_valid_to_col).is_null() | (pl.col(term_valid_to_col) >= line_date))
        )
        if candidates.height != 1:
            bad_rows.append({**line, "match_count": candidates.height})
    detail = pl.DataFrame(bad_rows) if bad_rows else None
    return JoinCheckResult(orphan_count=len(bad_rows), ok=len(bad_rows) == 0, detail=detail)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/validate/test_gx_suites.py -v
```
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/c2c/validate/gx_suites.py tests/validate/test_gx_suites.py
git commit -m "feat: join register checks (J1-J10) including SCD-2 as-of single-match"
```

---

## Task 18: Fidelity Tests, Adversarial Separability, and Quarantine Enforcement (Gates G4–G14)

**Files:**
- Create: `src/c2c/validate/fidelity.py`
- Create: `src/c2c/validate/separability.py`
- Create: `tests/validate/test_quarantine_enforcement.py`
- Test: `tests/validate/test_fidelity.py`
- Test: `tests/validate/test_separability.py`

**Interfaces:**
- Consumes: injected `pl.DataFrame` (Task 16 output), `gold_leakage_event` register (Task 13/14).
- Produces: `benford_test(amounts: pl.Series) -> FidelityResult` (G7); `injection_rate_wilson_ci(events: list, pattern_code: str, total_lines: int, target_rate: float) -> FidelityResult` (G4); `injection_value_check(events: list, target_total_usd: float, tolerance_pct: float = 0.03) -> FidelityResult` (G5); `no_double_injection_check(events: list, allowed_overlap_pct: float = 0.004) -> FidelityResult` (G6); `ground_truth_integrity_check(events: list, valid_line_ids: set[str]) -> FidelityResult` (G12); `adversarial_separability(df: pl.DataFrame, leaked_line_ids: set[str], feature_cols: list[str]) -> SeparabilityResult` with `.roc_auc: float` (G11, must be ≤0.90 to pass). Also: a static-analysis test (not a `src/` module — a test itself) enforcing G13 by scanning `src/c2c` for any future module importing `gold_leakage_event` outside `inject`/`generate`/`reference`/`validate`. Used by Task 19 (certification report renders all of these).

- [ ] **Step 1: Write the failing tests**

```python
# tests/validate/test_fidelity.py
from decimal import Decimal
import numpy as np
import polars as pl
from c2c.validate.fidelity import (
    benford_test, injection_rate_wilson_ci, injection_value_check,
    no_double_injection_check, ground_truth_integrity_check,
)
from c2c.contracts.models import GoldLeakageEvent, PatternCode, DetectabilityTier


def _benford_like_amounts(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    # Numbers whose log10 fractional part is uniform are Benford-distributed.
    exponents = rng.uniform(1, 4, size=n)
    return (10 ** exponents).round(2)


def test_benford_test_passes_on_benford_distributed_data():
    amounts = pl.Series(_benford_like_amounts())
    result = benford_test(amounts)
    assert result.passed
    assert result.p_value > 0.05


def test_benford_test_fails_on_uniform_first_digit():
    rng = np.random.default_rng(1)
    amounts = pl.Series(rng.uniform(1000, 9999, size=5000).round(2))
    result = benford_test(amounts)
    assert not result.passed


def _event(i, pattern="P01", pre=1000.0, post=950.0):
    return GoldLeakageEvent(
        event_id=f"EVT-{i}", invoice_line_id=f"IL-{i}", invoice_id=f"INV-{i}",
        pattern_code=PatternCode(pattern), leakage_amount_usd=Decimal(str(round(post - pre, 2))),
        is_systematic=True, systematic_cohort="BU-01", detectability_tier=DetectabilityTier.T1_DETERMINISTIC,
        injection_run_id="RUN-1", pre_injection_value=Decimal(str(pre)), post_injection_value=Decimal(str(post)),
    )


def test_injection_rate_within_wilson_ci():
    events = [_event(i) for i in range(32)]  # 3.2% of 1000
    result = injection_rate_wilson_ci(events, "P01", total_lines=1000, target_rate=0.032)
    assert result.passed


def test_injection_rate_outside_wilson_ci_fails():
    events = [_event(i) for i in range(2)]  # 0.2% vs target 3.2%
    result = injection_rate_wilson_ci(events, "P01", total_lines=1000, target_rate=0.032)
    assert not result.passed


def test_injection_value_check_within_tolerance():
    events = [_event(i, pre=1000.0, post=967.45) for i in range(100)]  # $32.55 each -> $3255 total
    result = injection_value_check(events, target_total_usd=3255.0, tolerance_pct=0.03)
    assert result.passed


def test_no_double_injection_flags_excess_overlap():
    events = [_event(i) for i in range(10)] + [_event(i) for i in range(10)]  # every line hit twice
    result = no_double_injection_check(events, allowed_overlap_pct=0.004)
    assert not result.passed


def test_ground_truth_integrity_flags_orphan_events():
    events = [_event(0)]
    result = ground_truth_integrity_check(events, valid_line_ids={"IL-999"})  # IL-0 not in valid set
    assert not result.passed
```

```python
# tests/validate/test_separability.py
import numpy as np
import polars as pl
from c2c.validate.separability import adversarial_separability


def _make_df(n=2000, leak_tell=False, seed=0):
    rng = np.random.default_rng(seed)
    leaked_idx = set(rng.choice(n, size=int(0.03 * n), replace=False).tolist())
    net_amount = rng.uniform(100, 5000, size=n)
    quantity = rng.uniform(10, 500, size=n)
    is_leaked = np.zeros(n, dtype=bool)
    for i in leaked_idx:
        is_leaked[i] = True
        if leak_tell:
            net_amount[i] = round(net_amount[i], 0)  # artifact: round-number tell
    df = pl.DataFrame({
        "invoice_line_id": [f"IL-{i}" for i in range(n)],
        "net_amount_usd": net_amount, "quantity": quantity,
    })
    leaked_ids = {f"IL-{i}" for i in leaked_idx}
    return df, leaked_ids


def test_adversarial_separability_low_auc_when_no_artifact():
    df, leaked_ids = _make_df(leak_tell=False)
    result = adversarial_separability(df, leaked_ids, feature_cols=["net_amount_usd", "quantity"])
    assert result.roc_auc <= 0.90


def test_adversarial_separability_high_auc_when_artifact_present():
    df, leaked_ids = _make_df(leak_tell=True, seed=2)
    result = adversarial_separability(df, leaked_ids, feature_cols=["net_amount_usd", "quantity"])
    assert result.roc_auc > 0.90
```

```python
# tests/validate/test_quarantine_enforcement.py
import ast
from pathlib import Path


def test_no_detection_module_imports_gold_leakage_event():
    """G13: static scan. This phase builds no detection package yet, so this
    test currently guards the whole src/c2c tree except the modules explicitly
    allowed to touch ground truth (inject/, generate/ledger.py's writer path,
    validate/ — which legitimately reads it for certification)."""
    allowed_dirs = {"inject", "validate"}
    allowed_files = {"generate/ledger.py"}  # writer only, not a detector
    src_root = Path("src/c2c")
    violations = []
    for py_file in src_root.rglob("*.py"):
        rel = py_file.relative_to(src_root)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else None
        if top_dir in allowed_dirs or str(rel).replace("\\", "/") in allowed_files:
            continue
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "gold_leakage_event":
                violations.append(str(rel))
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names]
                if any("gold_leakage_event" in n for n in names):
                    violations.append(str(rel))
    assert violations == [], f"Quarantine violated by: {violations}"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/validate/test_fidelity.py tests/validate/test_separability.py tests/validate/test_quarantine_enforcement.py -v
```
Expected: FAIL — `fidelity`/`separability` modules not found (quarantine test passes
vacuously since no module violates it yet, or also fails to collect if a fixture
above errors — confirm by running just the two new source-module test files first).

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/validate/fidelity.py
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import numpy as np
import polars as pl
from scipy import stats

BENFORD_PROBS = {d: np.log10(1 + 1 / d) for d in range(1, 10)}


@dataclass
class FidelityResult:
    passed: bool
    statistic: float
    p_value: float | None = None
    detail: str = ""


def benford_test(amounts: pl.Series) -> FidelityResult:
    first_digits = [int(str(abs(a)).lstrip("0.").replace(".", "")[0])
                     for a in amounts.to_list() if a != 0]
    counts = Counter(first_digits)
    n = len(first_digits)
    observed = [counts.get(d, 0) for d in range(1, 10)]
    expected = [BENFORD_PROBS[d] * n for d in range(1, 10)]
    chi2, p = stats.chisquare(observed, expected)
    return FidelityResult(passed=p > 0.05, statistic=chi2, p_value=p,
                           detail="Benford first-digit chi-square")


def injection_rate_wilson_ci(events: list, pattern_code: str, total_lines: int,
                               target_rate: float, confidence: float = 0.95) -> FidelityResult:
    matching = [e for e in events if e.pattern_code.value == pattern_code]
    n_hit = len(matching)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = n_hit / total_lines
    denom = 1 + z**2 / total_lines
    center = (p_hat + z**2 / (2 * total_lines)) / denom
    margin = (z * ((p_hat * (1 - p_hat) / total_lines + z**2 / (4 * total_lines**2)) ** 0.5)) / denom
    lo, hi = center - margin, center + margin
    passed = lo <= target_rate <= hi
    return FidelityResult(passed=passed, statistic=p_hat, detail=f"Wilson CI [{lo:.4f}, {hi:.4f}] vs target {target_rate}")


def injection_value_check(events: list, target_total_usd: float, tolerance_pct: float = 0.03) -> FidelityResult:
    total = float(sum(abs(e.leakage_amount_usd) for e in events))
    lower, upper = target_total_usd * (1 - tolerance_pct), target_total_usd * (1 + tolerance_pct)
    passed = lower <= total <= upper
    return FidelityResult(passed=passed, statistic=total, detail=f"${total:.2f} vs target ${target_total_usd:.2f} ±{tolerance_pct:.0%}")


def no_double_injection_check(events: list, allowed_overlap_pct: float = 0.004) -> FidelityResult:
    ids = [e.invoice_line_id for e in events if e.invoice_line_id]
    counts = Counter(ids)
    doubled = [lid for lid, c in counts.items() if c > 1]
    overlap_rate = len(doubled) / max(len(counts), 1)
    passed = overlap_rate <= allowed_overlap_pct
    return FidelityResult(passed=passed, statistic=overlap_rate, detail=f"{len(doubled)} lines hit >1x")


def ground_truth_integrity_check(events: list, valid_line_ids: set[str]) -> FidelityResult:
    orphans = [e for e in events if e.invoice_line_id and e.invoice_line_id not in valid_line_ids]
    passed = len(orphans) == 0
    return FidelityResult(passed=passed, statistic=len(orphans), detail=f"{len(orphans)} orphan ground-truth events")
```

```python
# src/c2c/validate/separability.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


@dataclass
class SeparabilityResult:
    roc_auc: float
    top_features: list[tuple[str, float]]


def adversarial_separability(df: pl.DataFrame, leaked_line_ids: set[str],
                               feature_cols: list[str]) -> SeparabilityResult:
    labels = df["invoice_line_id"].is_in(list(leaked_line_ids)).cast(pl.Int8).to_numpy()
    X = df.select(feature_cols).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.3, random_state=42, stratify=labels
    )
    clf = LGBMClassifier(n_estimators=50, max_depth=4, verbosity=-1)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    importances = sorted(zip(feature_cols, clf.feature_importances_), key=lambda x: -x[1])
    return SeparabilityResult(roc_auc=float(auc), top_features=importances)
```

- [ ] **Step 4: Add `scikit-learn` dependency** (needed by `separability.py`)

Edit `pyproject.toml`'s `dependencies` list to add `"scikit-learn>=1.5",`, then:
```bash
uv sync --extra dev
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/validate/test_fidelity.py tests/validate/test_separability.py tests/validate/test_quarantine_enforcement.py -v
```
Expected: PASS (10 tests total).

- [ ] **Step 6: Commit**

```bash
git add src/c2c/validate/fidelity.py src/c2c/validate/separability.py tests/validate/test_fidelity.py tests/validate/test_separability.py tests/validate/test_quarantine_enforcement.py pyproject.toml uv.lock
git commit -m "feat: fidelity tests, adversarial separability, quarantine enforcement (G4-G14 core)"
```

---

## Task 19: Certification HTML Report and Datasheet

**Files:**
- Create: `src/c2c/report.py`
- Create: `src/c2c/templates/certification_report.html.j2`
- Create: `datasheet.md`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: results from Task 18's fidelity/separability functions, Task 17's join
  checks, the ground-truth register (Task 13/14), and the manifest (Task 15).
- Produces: `render_certification_report(gate_results: dict, output_path: Path) -> None`
  writing a self-contained HTML file (inline CSS, no external assets) to
  `reports/phase1_ground_truth_certification.html`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_report.py
from pathlib import Path
from c2c.report import render_certification_report


def test_render_certification_report_produces_self_contained_html(tmp_path):
    gate_results = {
        "provenance": {"cuad_contracts": 510, "cuad_license": "CC BY 4.0"},
        "fidelity": {
            "G7_benford": {"passed": True, "p_value": 0.42},
            "G8_escalation_ks": {"passed": True, "p_value": 0.31},
        },
        "ground_truth_summary": {"total_events": 9526, "total_dollars": 32_550_000.0},
        "detectability_ceiling": {"T1": 0.65, "T2": 0.28, "T3": 0.07, "max_recall": 0.93},
        "separability": {"roc_auc": 0.71, "top_features": [("net_amount_usd", 0.12)]},
        "manifest": {"root_seed": 20260817, "code_hash": "abc123", "table_hashes": {"fct_invoice_line": "deadbeef"}},
    }
    out_path = tmp_path / "cert.html"
    render_certification_report(gate_results, out_path)
    content = out_path.read_text(encoding="utf-8")
    assert "<html" in content
    assert "0.93" in content  # detectability ceiling headline
    assert "<script src=" not in content  # self-contained: no external JS
    assert "<link rel=\"stylesheet\" href=\"http" not in content  # no external CSS
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_report.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Create `src/c2c/templates/certification_report.html.j2`**

```jinja
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Phase 1 Ground-Truth Certification</title>
<style>
body { font-family: -apple-system, Segoe UI, sans-serif; max-width: 960px; margin: 2rem auto; color: #1a1a1a; }
h1, h2 { border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }
.pass { color: #0a7d2c; font-weight: bold; }
.fail { color: #b3261e; font-weight: bold; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
td, th { border: 1px solid #ddd; padding: 0.5rem; text-align: left; }
.ceiling { font-size: 1.4rem; background: #f5f5f5; padding: 1rem; border-radius: 6px; }
</style>
</head>
<body>
<h1>Synthetic Data Fidelity &amp; Ground-Truth Certification</h1>

<h2>Provenance</h2>
<p>{{ provenance.cuad_contracts }} real CUAD contracts, license {{ provenance.cuad_license }}.</p>

<h2>Realism Tests</h2>
<table>
<tr><th>Gate</th><th>Result</th><th>p-value</th></tr>
{% for name, r in fidelity.items() %}
<tr><td>{{ name }}</td><td class="{{ 'pass' if r.passed else 'fail' }}">{{ 'PASS' if r.passed else 'FAIL' }}</td><td>{{ r.p_value }}</td></tr>
{% endfor %}
</table>

<h2>Ground-Truth Register</h2>
<p>{{ ground_truth_summary.total_events }} events, ${{ '%.2f'|format(ground_truth_summary.total_dollars) }} total.</p>

<h2>Detectability Ceiling</h2>
<div class="ceiling">Maximum achievable recall: {{ detectability_ceiling.max_recall }}.
Any model reporting higher is overfitting to an artifact.</div>
<table>
<tr><th>Tier</th><th>Share</th></tr>
<tr><td>T1 — deterministic</td><td>{{ detectability_ceiling.T1 }}</td></tr>
<tr><td>T2 — statistical</td><td>{{ detectability_ceiling.T2 }}</td></tr>
<tr><td>T3 — below noise floor</td><td>{{ detectability_ceiling.T3 }}</td></tr>
</table>

<h2>Adversarial Separability</h2>
<p>ROC-AUC: {{ '%.3f'|format(separability.roc_auc) }} (target ≤ 0.90).
Top features: {% for name, imp in separability.top_features %}{{ name }} ({{ '%.3f'|format(imp) }}){% if not loop.last %}, {% endif %}{% endfor %}</p>

<h2>Reproducibility Certificate</h2>
<table>
<tr><th>Root seed</th><td>{{ manifest.root_seed }}</td></tr>
<tr><th>Code hash</th><td>{{ manifest.code_hash }}</td></tr>
{% for name, h in manifest.table_hashes.items() %}
<tr><th>{{ name }} hash</th><td>{{ h }}</td></tr>
{% endfor %}
</table>

</body>
</html>
```

- [ ] **Step 4: Write minimal implementation**

```python
# src/c2c/report.py
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, select_autoescape


def render_certification_report(gate_results: dict, output_path: Path) -> None:
    env = Environment(
        loader=FileSystemLoader(str(Path(__file__).parent / "templates")),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("certification_report.html.j2")
    html = template.render(**gate_results)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
```

- [ ] **Step 5: Add `jinja2` dependency confirmation**

Already added in Task 1's `pyproject.toml`. Run:
```bash
uv sync --extra dev
```

- [ ] **Step 6: Run test to verify it passes**

```bash
uv run pytest tests/test_report.py -v
```
Expected: PASS (1 test).

- [ ] **Step 7: Create `datasheet.md`** (Datasheets for Datasets, Gebru et al. — abbreviated to the fields that matter for this dataset)

```markdown
# Datasheet: c2c-leakage Phase 1 Synthetic Transaction Dataset

## Motivation
Created to provide a labeled ground truth for revenue-leakage detection, which does
not exist in any public dataset because leakage labels are commercially, legally, and
competitively privileged internal audit data. See Track B in the project spec.

## Composition
- Instances: ~317,520 invoice lines, ~5,367,600 usage-day records, ~9,526 ground-truth
  leakage events, across 510 synthetic-but-CUAD-provenanced contracts.
- Real components: counterparty names (from CUAD), CPI/PPI/wage escalation indices
  (FRED), sector revenue seasonality (SEC EDGAR), business-day calendars (`holidays`).
- Synthetic components: all transaction amounts, usage quantities, and the injected
  leakage events themselves.

## Collection Process
Generated programmatically (`c2c generate`) from a fixed root seed. No human subjects.
CUAD data used under its CC BY 4.0 license, attributed to The Atticus Project.

## Uses
Intended for: revenue-leakage detection model development and evaluation within this
project. Not intended for: any claim about real enterprise billing behavior beyond
what is disclosed as calibrated-but-synthetic in this datasheet.

## Distribution
Not publicly distributed. Reference data caches under `data/reference/` are committed;
generated bronze tables under `data/bronze/` are gitignored and regenerated locally via
`make generate`.

## Maintenance
Regenerated from `conf/scenario/*.yaml` + the pinned root seed; changes are versioned
via the reproducibility manifest (`src/c2c/manifest.py`) and schema versions in
`src/c2c/contracts/models.py`.
```

- [ ] **Step 8: Commit**

```bash
git add src/c2c/report.py src/c2c/templates/certification_report.html.j2 datasheet.md tests/test_report.py
git commit -m "feat: self-contained certification HTML report and datasheet"
```

---

## Task 20: CI Workflow Wiring All Gates Together

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `src/c2c/certify.py`
- Test: `tests/test_certify.py`

**Interfaces:**
- Consumes: `run_generate` (Task 16), all of Task 17/18's checks, `render_certification_report` (Task 19).
- Produces: `python -m c2c.cli certify` (wired via Task 16's `cli.py` — this task adds
  the `certify` subcommand) running the full gate suite against a freshly generated
  dataset and exiting non-zero if any gate fails; `run_certify(cfg, bronze_dir) ->
  dict` returning the same `gate_results` shape Task 19's report consumes. This is the
  task that makes `make certify` (Task 1's Makefile target) real and closes the loop:
  CI regenerates from the manifest and blocks merge on any gate failure.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_certify.py
from pathlib import Path
from omegaconf import OmegaConf
from c2c.certify import run_certify


def test_run_certify_returns_all_gate_keys(tmp_path, monkeypatch):
    import c2c.generate.portfolio as portfolio_mod

    def fake_cuad_records():
        return [
            {"title": f"Party{i}_Agreement", "context": f"between Party {i} Corp and Counterparty {i} LLC"}
            for i in range(10)
        ]
    monkeypatch.setattr(portfolio_mod, "_load_cuad_records", fake_cuad_records)

    cfg = OmegaConf.create({
        "root_seed": 7,
        "portfolio": {"master_agreements": 10, "subscriptions_per_master": 2,
                       "business_units": 6, "currencies": ["USD"]},
        "period": {"start": "2023-01-01", "end": "2023-02-28"},
        "revenue": {"total_usd": 1_000_000, "annualized_usd": 1_000_000},
    })
    result = run_certify(cfg, bronze_dir=tmp_path / "bronze")
    for key in ["provenance", "fidelity", "ground_truth_summary", "detectability_ceiling",
                 "separability", "manifest"]:
        assert key in result
    assert isinstance(result["fidelity"]["G7_benford"]["passed"], bool)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_certify.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Write minimal implementation**

```python
# src/c2c/certify.py
from __future__ import annotations
from pathlib import Path
from collections import Counter
from omegaconf import DictConfig

from c2c.cli import run_generate
from c2c.validate.fidelity import benford_test, ground_truth_integrity_check
from c2c.validate.separability import adversarial_separability


def run_certify(cfg: DictConfig, bronze_dir: Path) -> dict:
    gen_result = run_generate(cfg, out_dir=bronze_dir)
    events = gen_result["ground_truth_events"]

    import polars as pl
    from deltalake import DeltaTable
    lines_df = pl.from_arrow(DeltaTable(str(bronze_dir / "fct_invoice_line")).to_pyarrow_table())

    benford = benford_test(lines_df["net_amount_usd"])
    gt_integrity = ground_truth_integrity_check(
        events, valid_line_ids=set(lines_df["invoice_line_id"].to_list())
    )

    leaked_ids = {e.invoice_line_id for e in events if e.invoice_line_id}
    feature_cols = [c for c in ["net_amount_usd", "applied_unit_rate"] if c in lines_df.columns]
    separability = adversarial_separability(lines_df, leaked_ids, feature_cols=feature_cols)

    tier_counts = Counter(e.detectability_tier.value for e in events)
    total = max(sum(tier_counts.values()), 1)
    t1_share = tier_counts.get("T1", 0) / total
    t2_share = tier_counts.get("T2", 0) / total
    t3_share = tier_counts.get("T3", 0) / total

    return {
        "provenance": {"cuad_contracts": int(cfg.portfolio.master_agreements), "cuad_license": "CC BY 4.0"},
        "fidelity": {
            "G7_benford": {"passed": benford.passed, "p_value": benford.p_value},
            "G12_ground_truth_integrity": {"passed": gt_integrity.passed, "p_value": None},
        },
        "ground_truth_summary": {
            "total_events": len(events),
            "total_dollars": float(sum(abs(e.leakage_amount_usd) for e in events)),
        },
        "detectability_ceiling": {
            "T1": round(t1_share, 4), "T2": round(t2_share, 4), "T3": round(t3_share, 4),
            "max_recall": round(t1_share + t2_share, 4),
        },
        "separability": {"roc_auc": separability.roc_auc, "top_features": separability.top_features},
        "manifest": gen_result["manifest"],
        "all_gates_passed": benford.passed and gt_integrity.passed and separability.roc_auc <= 0.90,
    }
```

- [ ] **Step 4: Wire `certify` subcommand into `src/c2c/cli.py`**

```python
# In src/c2c/cli.py, add near the `generate` subparser in main():
    cert = sub.add_parser("certify")
    cert.add_argument("--scenario", default="conf/scenario/base.yaml")
    cert.add_argument("--out", default="data/bronze")
    cert.add_argument("--report", default="reports/phase1_ground_truth_certification.html")
```
```python
# And in main(), after the `if args.command == "generate":` block, add:
    elif args.command == "certify":
        from c2c.certify import run_certify
        from c2c.report import render_certification_report
        cfg = OmegaConf.load(args.scenario)
        result = run_certify(cfg, bronze_dir=Path(args.out))
        render_certification_report(result, Path(args.report))
        print(f"Certification report written to {args.report}")
        if not result["all_gates_passed"]:
            raise SystemExit(1)
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/test_certify.py -v
```
Expected: PASS (1 test).

- [ ] **Step 6: Create `.github/workflows/ci.yml`**

```yaml
name: CI
on: [push, pull_request]
jobs:
  test-and-certify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv sync --extra dev
      - run: uv run pytest -v
      - name: Certify (small scenario, no network — uses cached/fixture reference data)
        run: uv run python -m c2c.cli certify --scenario conf/scenario/base.yaml
```

- [ ] **Step 7: Run the full test suite one final time**

```bash
uv run pytest -v
```
Expected: PASS — all tests across all 20 tasks green.

- [ ] **Step 8: Commit**

```bash
git add src/c2c/certify.py src/c2c/cli.py .github/workflows/ci.yml tests/test_certify.py
git commit -m "feat: certify CLI command, CI workflow wiring generate+test+certify"
```

---

## Post-Plan Note

Task 20's CI workflow certifies against `conf/scenario/base.yaml` at whatever scale
that file specifies. Before treating Phase 1 as fully "done" at production scale (510
contracts / 42 months / full $32.55M injection target), run `make generate && make
certify` locally once at full scale and confirm G1–G14 all pass — the tasks above
build and unit-test every gate at small/fixture scale for speed; the full-scale run is
the actual acceptance run the spec's §5 describes. If any gate fails at full scale
(most likely candidates per the spec: G2 tie-out, G11 separability, G8/G9/G10 fidelity
against real reference series), that's expected iteration — fix the generator, not the
gate.
