# Datasheet: c2c-leakage Phase 1 Synthetic Transaction Dataset

## Motivation
Created to provide a labeled ground truth for revenue-leakage detection, which does
not exist in any public dataset because leakage labels are commercially, legally, and
competitively privileged internal audit data. See Track B in the project spec.

## Composition
- Instances: ~317,520 invoice lines, ~5,367,600 usage-day records, ~9,526 ground-truth
  leakage events, across 510 synthetic-but-CUAD-provenanced contracts.
- Real components: counterparty names (from CUAD), CPI/PPI/wage escalation indices
  (FRED), sector revenue seasonality (SEC EDGAR), business-day calendars (`holidays`).
- Synthetic components: all transaction amounts, usage quantities, and the injected
  leakage events themselves.

## Collection Process
Generated programmatically (`c2c generate`) from a fixed root seed. No human subjects.
CUAD data used under its CC BY 4.0 license, attributed to The Atticus Project.

## Uses
Intended for: revenue-leakage detection model development and evaluation within this
project. Not intended for: any claim about real enterprise billing behavior beyond
what is disclosed as calibrated-but-synthetic in this datasheet.

## Distribution
Not publicly distributed. Reference data caches under `data/reference/` are committed;
generated bronze tables under `data/bronze/` are gitignored and regenerated locally via
`make generate`.

## Maintenance
Regenerated from `conf/scenario/*.yaml` + the pinned root seed; changes are versioned
via the reproducibility manifest (`src/c2c/manifest.py`) and schema versions in
`src/c2c/contracts/models.py`.
