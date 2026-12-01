# Datasheet: c2c-leakage Phase 1 Synthetic Transaction Dataset

## Motivation
Created to provide a labeled ground truth for revenue-leakage detection, which does
not exist in any public dataset because leakage labels are commercially, legally, and
competitively privileged internal audit data. See Track B in the project spec.

## Composition
- Instances: 326,142 invoice lines (monthly billing cadence: 173,880 BASE, 138,168
  OVERAGE, 14,094 SLA_CREDIT), ~5,367,600 usage-day records (generated, not yet
  persisted), 19,739 ground-truth leakage events (P01 5,564, P02 4,097, P03 395,
  P04 6,781, P05 2,902), across 510 contracts from the CUAD corpus. Ledger revenue is
  about $1.83B over 42 months; injected leakage totals about $6.0M (~0.33% of revenue,
  below the 1-5% industry band the design targets).
  Figures are from the base scenario at root seed 20260817.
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
