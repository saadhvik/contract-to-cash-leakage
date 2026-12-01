from __future__ import annotations
from datetime import date
from decimal import Decimal
import numpy as np
from omegaconf import DictConfig

from c2c.generate.rng import child_rng, scenario_root_seed
from c2c.contracts.models import DimContract, ContractTermsGold, TermType, LabelProvenance

_INDEX_CODES = ["FIXED", "CPIAUCSL", "PPIACO", "ECIWAG"]


def generate_gold_terms(contracts: list[DimContract], scenario_cfg: DictConfig) -> list[ContractTermsGold]:
    rng = child_rng("terms", root_seed=scenario_root_seed(scenario_cfg))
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
        # log-uniform so invoice amounts follow Benford's law (G7)
        unit_price = Decimal(str(round(10 ** rng.uniform(1, np.log10(500)), 2)))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T4", term_type=TermType.T4_RATE,
            uom="UNIT", unit_price=unit_price,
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

        committed = Decimal(str(round(10 ** rng.uniform(np.log10(8), np.log10(200)), 2)))
        terms.append(ContractTermsGold(
            term_id=f"{c.contract_id}-T6", term_type=TermType.T6_VOLUME,
            committed_units=committed, overage_rate=(unit_price * Decimal(str(round(rng.uniform(1.1, 1.6), 3)))).quantize(Decimal("0.01")),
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
            # shortfall_threshold_pct makes the band a real severity tier that
            # rate_period can look up against a breach's measured shortfall,
            # rather than an unordered list where the last entry always won.
            credit_schedule=[
                {"breach_band": "MINOR", "credit_pct": 0.02, "shortfall_threshold_pct": 0.0},
                {"breach_band": "MAJOR", "credit_pct": 0.05, "shortfall_threshold_pct": 0.05},
                {"breach_band": "CRITICAL", "credit_pct": 0.10, "shortfall_threshold_pct": 0.10},
            ],
            credit_cap_pct=Decimal("0.20"),
            label_provenance=LabelProvenance.PROJECT_GOLD, **base,
        ))

    return terms
