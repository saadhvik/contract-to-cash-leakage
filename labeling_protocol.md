# Gold Label Protocol — T3, T5, T7, T8

These four term types have no direct CUAD annotation category and require
project-authored gold labels.

## Sample and Sizing

- Label 200 contracts (of 510) for T3 (payment terms), T5 (escalation),
  T7 (discount/rebate), T8 (SLA credit schedule). n=200 supports field-level
  F1 with a 95% CI half-width of approximately ±0.05 at expected F1 ≈ 0.85.
- Double-label 50 of the 200 on a separate pass, at least 48 hours after the
  first pass, by the same or a different annotator, to measure agreement
  without short-term memory contaminating the second pass.

## Agreement Targets

- Categorical fields (index_code, uom, breach_band): Cohen's κ ≥ 0.80.
- Numeric fields (escalation_pct, net_days, discount_pct, credit_pct):
  exact-match rate ≥ 0.90 after rounding to the field's contractual precision.
- If either target is missed on a field, the adjudication rule below resolves
  disagreements; the field is flagged in the certification report regardless.

## Adjudication Rule

For any clause where the two labels disagree: a third pass re-reads the
source clause text (not the two conflicting labels) and selects the value
literally stated in the contract text. If the clause is genuinely ambiguous
(no literal value derivable), the field is marked `label_provenance =
PROJECT_GOLD` with a `confidence = LOW` note in the label's audit trail, and
excluded from F1 denominator in Phase 2's headline metric (but retained,
flagged, in the full results table).

## Versioning

Gold labels are schema-versioned events, never in-place edits. A correction
to an existing label creates a new `label_version` row; the prior version is
retained with `superseded_by` set. This preserves a full audit trail of every
correction, which the certification report's provenance panel surfaces.
