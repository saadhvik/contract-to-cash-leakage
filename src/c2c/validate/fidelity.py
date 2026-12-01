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
    # At ledger scale (hundreds of thousands of rows) the chi-square test is over-powered:
    # any trivial deviation yields p ~ 0. For large samples the standard forensic-accounting
    # criterion is Nigrini's mean absolute deviation (MAD); <= 0.012 is "acceptable conformity".
    # Small samples keep the classical chi-square p > 0.05 test.
    observed_share = [o / n for o in observed]
    mad = sum(abs(o - BENFORD_PROBS[d]) for o, d in zip(observed_share, range(1, 10))) / 9
    if n >= 10_000:
        return FidelityResult(passed=mad <= 0.012, statistic=mad, p_value=p,
                               detail=f"Benford first-digit MAD={mad:.4f} (<=0.012 acceptable); chi-square p={p:.3g}")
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
