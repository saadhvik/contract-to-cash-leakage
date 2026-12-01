from __future__ import annotations
import polars as pl
from omegaconf import DictConfig

from c2c.generate.rng import child_rng, scenario_root_seed

_DEVIATION_RATES = {
    "PRORATION": 0.06,
    "APPROVED_OFF_TIER_DISCOUNT": 0.018,
    "GOODWILL_CREDIT": 0.011,
    "TERM_EXTENSION": 0.009,
    "TIER_UPGRADE": 0.013,
}


def apply_legitimate_deviations(lines: pl.DataFrame, scenario_cfg: DictConfig) -> pl.DataFrame:
    rng = child_rng("legitimate_deviations", root_seed=scenario_root_seed(scenario_cfg))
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
