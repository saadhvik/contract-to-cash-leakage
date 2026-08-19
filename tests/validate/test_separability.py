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
