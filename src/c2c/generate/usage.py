from __future__ import annotations
from datetime import date, timedelta
from decimal import Decimal
import polars as pl
from omegaconf import DictConfig

from c2c.generate.rng import child_rng, scenario_root_seed
from c2c.reference.calendars import is_business_day
from c2c.contracts.models import ContractTermsGold, TermType


def generate_usage(
    subscriptions: pl.DataFrame,
    terms: list[ContractTermsGold],
    scenario_cfg: DictConfig,
    start: date,
    end: date,
) -> pl.DataFrame:
    rng = child_rng("usage", root_seed=scenario_root_seed(scenario_cfg))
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
