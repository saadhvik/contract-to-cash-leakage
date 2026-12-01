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


def test_root_seed_controls_clean_world_generation():
    # Regression: terms.py ignored cfg.root_seed and always used the module
    # default, so scenario-level reseeding silently had no effect.
    base = OmegaConf.load("conf/scenario/base.yaml")
    cfg_a = OmegaConf.merge(base, {"root_seed": 1})
    cfg_b = OmegaConf.merge(base, {"root_seed": 2})
    contracts = _sample_contracts(10)
    rates_a = [t.unit_price for t in generate_gold_terms(contracts, cfg_a)
               if t.term_type == TermType.T4_RATE]
    rates_b = [t.unit_price for t in generate_gold_terms(contracts, cfg_b)
               if t.term_type == TermType.T4_RATE]
    assert rates_a != rates_b, "root_seed had no effect on generated terms"
    # ...and the same seed still reproduces exactly.
    assert rates_a == [t.unit_price for t in generate_gold_terms(contracts, cfg_a)
                        if t.term_type == TermType.T4_RATE]
