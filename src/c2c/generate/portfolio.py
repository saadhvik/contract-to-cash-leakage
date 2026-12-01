from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from datetime import date, timedelta
import polars as pl
from omegaconf import DictConfig

from c2c.generate.rng import child_rng, scenario_root_seed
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


CUAD_CACHE_FILENAME = "cuad_records.parquet"


def _load_cuad_records(cache_dir: Path | None = None) -> list[dict]:
    """Load deduplicated CUAD records, caching them under `cache_dir`.

    Mirrors the cache-first pattern in `c2c.reference.fred.fetch_fred_series`:
    the HuggingFace download happens once, then every later call reads parquet.
    """
    cache_file = Path(cache_dir) / CUAD_CACHE_FILENAME if cache_dir else None
    if cache_file is not None and cache_file.exists():
        return pl.read_parquet(cache_file).to_dicts()

    from datasets import load_dataset

    # The original CUAD loading script is no longer supported by `datasets`; the
    # auto-converted parquet branch is equivalent. CUAD's 510 contracts are split
    # across the train (408) and test (102) splits, so read both.
    seen_titles = set()
    records = []
    for split in ("train", "test"):
        ds = load_dataset("theatticusproject/cuad-qa", split=split,
                          revision="refs/convert/parquet")
        for row in ds:
            if row["title"] in seen_titles:
                continue
            seen_titles.add(row["title"])
            records.append({"title": row["title"], "context": row["context"]})

    if cache_file is not None and records:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(records).write_parquet(cache_file)
    return records


def extract_cuad_party_names(records: list[dict]) -> list[str]:
    """Return exactly TWO names per record, in record order.

    The fixed stride matters: `build_portfolio` reads `party_names[i * 2]` for
    record `i`. Appending only one entry for a non-matching record would shift
    every later customer's name off its own contract's `cuad_source_file`,
    silently mis-attributing CUAD provenance.
    """
    names: list[str] = []
    for r in records:
        match = _PARTY_PATTERN.search(r["context"])
        if match:
            names.extend([match.group(1).strip(), match.group(2).strip()])
        else:
            fallback = r["title"].replace("_", " ").replace("-", " ")
            names.extend([fallback, fallback])
    return names


@dataclass
class PortfolioResult:
    customers: list[DimCustomer]
    contracts: list[DimContract]
    business_units: list[DimBusinessUnit]
    subscriptions: pl.DataFrame


def build_portfolio(scenario_cfg: DictConfig, cache_dir: Path) -> PortfolioResult:
    rng = child_rng("portfolio", root_seed=scenario_root_seed(scenario_cfg))
    records = _load_cuad_records(cache_dir)[: scenario_cfg.portfolio.master_agreements]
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
