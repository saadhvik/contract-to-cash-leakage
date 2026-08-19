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
