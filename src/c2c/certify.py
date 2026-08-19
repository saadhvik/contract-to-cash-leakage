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
            "G7_benford": {"passed": bool(benford.passed), "p_value": benford.p_value},
            "G12_ground_truth_integrity": {"passed": bool(gt_integrity.passed), "p_value": None},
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
