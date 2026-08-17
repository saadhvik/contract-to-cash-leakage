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
