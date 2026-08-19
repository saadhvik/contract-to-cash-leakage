from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


@dataclass
class SeparabilityResult:
    roc_auc: float
    top_features: list[tuple[str, float]]


def adversarial_separability(df: pl.DataFrame, leaked_line_ids: set[str],
                               feature_cols: list[str]) -> SeparabilityResult:
    labels = df["invoice_line_id"].is_in(list(leaked_line_ids)).cast(pl.Int8).to_numpy()
    X_raw = df.select(feature_cols).to_numpy()
    # Engineer a fractional-part feature per column: rounding artifacts (a common
    # synthetic-data "tell") collapse the decimal remainder to ~0, which is
    # invisible to axis-aligned tree splits on the raw continuous value alone.
    frac_parts = np.abs(X_raw - np.round(X_raw))
    frac_cols = [f"{c}__frac" for c in feature_cols]
    X = np.column_stack([X_raw, frac_parts])
    all_cols = list(feature_cols) + frac_cols
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.3, random_state=42, stratify=labels
    )
    clf = LGBMClassifier(n_estimators=50, max_depth=4, verbosity=-1)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    importances = sorted(zip(all_cols, clf.feature_importances_), key=lambda x: -x[1])
    return SeparabilityResult(roc_auc=float(auc), top_features=importances)
