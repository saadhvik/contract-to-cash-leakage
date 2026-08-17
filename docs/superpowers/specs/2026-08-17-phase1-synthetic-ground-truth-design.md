# Phase 1 — Synthetic Transaction Generation with Certified Ground Truth

**Status:** Approved design, pending final user sign-off before implementation plan
**Date:** 2026-08-17
**Project:** Contract-to-Cash Revenue Leakage Intelligence Platform

## 0. Context

This is Phase 1 of a multi-phase platform. Full project scope (all phases) is out of
scope for this document — this spec covers **only** the synthetic transaction
generation + certified ground-truth pipeline, as fully specified by the user. Later
phases (RAG extraction from CUAD contracts, dbt/Delta transforms, detection models,
dashboards) each get their own spec when we get there.

**Dual-track ground truth architecture** (the core decision this phase implements):

| Track | What it is | Provenance | What it certifies |
|---|---|---|---|
| A — Contract | 510 real CUAD contracts, ~13k lawyer-authored clause annotations, CC BY 4.0 | Real | Extraction F1 vs. real human legal labels (Phase 2) |
| B — Transaction | 318k invoice lines, 5.4M usage-day records, calibrated to real public series | Synthesized, real-calibrated | Detection precision/recall vs. injected ground truth (this phase produces it) |

Track B is synthetic because no public dataset of labeled enterprise leakage exists —
labels are commercially/legally/competitively privileged. Synthesis is the only way to
obtain ground truth. This phase's job is to make that synthetic data statistically
indefensible-to-attack: calibrated against real reference series, tested for realism,
adversarially checked for label leakage, and shipped with a published detectability
ceiling before any detector is built.

## 1. Environment & Setup (resolved this session)

- **Location:** `C:\Users\saadh\Downloads\c2c-leakage` (Windows path), a fresh git repo.
  Also reachable from WSL at `/mnt/c/Users/saadh/Downloads/c2c-leakage`.
- **Runtime:** WSL2 Ubuntu 24.04 LTS (installed this session — no WSL distro existed
  before except `docker-desktop`). Default user `saadh`, Python 3.12.3 (system), `uv`
  installed to `~/.local/bin`. All Phase 1 commands run inside this WSL distro, not
  native Windows Python — `deltalake`/`polars`/`duckdb` wheels and toolchains are more
  reliable on Linux, and the repo path under `/mnt/c/...` keeps files visible to both
  Windows Explorer and WSL tools.
- **External data access:** User will obtain a free FRED API key and HuggingFace
  access for CUAD themselves. Code must:
  - Read keys from a `.env` file (`FRED_API_KEY`, optionally `HF_TOKEN`), never hardcode them.
  - Fail with a clear, actionable error message if a key is missing (name the env var,
    name the file to create) rather than a raw stack trace.
  - Cache every external pull to `data/reference/*.parquet` on first success, so repeat
    runs and CI do not re-hit the network.
- **Scope for this pass:** Full Phase 1 exactly as designed by the user — repo
  skeleton, reference ingestion, portfolio/terms/usage/rating engine, clean-world
  tie-out, legitimate-deviation layer, all 5 leakage injectors, full Great Expectations
  suite + join register, fidelity/separability tests, reproducibility manifest, CI, the
  HTML certification report, and the datasheet. No deferred sub-scope.

## 2. Repository Layout

```
c2c-leakage/
├── conf/
│   ├── scenario/{base.yaml, leakage_default.yaml, leakage_stress.yaml}
│   └── reference/{fred_series.yaml, seasonality_sector.yaml}
├── src/c2c/
│   ├── contracts/{models.py, registry.py}
│   ├── reference/{fred.py, edgar.py, calendars.py}
│   ├── generate/{portfolio.py, terms.py, usage.py, rating.py, legitimate.py, ledger.py}
│   ├── inject/{base.py, p01_escalation.py, p02_discount.py, p03_sla_credit.py,
│   │            p04_payment_terms.py, p05_overage.py, ledger_gt.py}
│   ├── validate/{gx_suites.py, fidelity.py, separability.py, tieout.py}
│   └── manifest.py
├── data/{reference/ (committed), bronze/ (gitignored)}
├── reports/phase1_ground_truth_certification.html
├── tests/
├── datasheet.md
└── .env.example
```

Runtime: Python 3.12, Polars, DuckDB, `deltalake` (rust writer), Pydantic v2,
OmegaConf, Great Expectations (GX Core 1.x), pytest, Hypothesis, scipy, numpy, pandas,
pyarrow, holidays, fredapi, `datasets` (HF). No Spark, no dbt, no MLflow, no
LangChain/GPT-4, no DVC/LakeFS in this phase — all deferred to later phases or
rejected outright (see §7).

## 3. Data Model (schemas as Pydantic v2, single source of truth)

Each Pydantic model emits (a) the Delta schema, (b) a GE suite skeleton, (c) later the
dbt source contract — one definition, no drift. Core tables and their load-bearing
constraints:

- **dim_customer** — real legal entity names extracted from CUAD parties; FK'd business unit/sector/currency/source_system.
- **dim_contract** — `cuad_source_file` column carries real provenance; SCD-friendly status.
- **contract_terms_gold** — the spine. 8 term types T1–T8 (effective/renewal dates,
  payment terms, rate schedule, escalation, volume/overage, discount/rebate, SLA
  credits), SCD-2 (`valid_from`/`valid_to`, non-overlapping per contract+type),
  `label_provenance` ∈ {CUAD_HUMAN, PROJECT_GOLD} as a first-class column.
- **fct_usage_daily** — daily metered usage, real holiday/business-day calendar, idempotency key.
- **fct_invoice_line** — the fact table. Decimal(18,2) amounts, banker's rounding,
  `approval_ref`/`amendment_id`/`case_id` justification keys, `_gen_run_id` lineage.
  **Never carries an `is_leaked` flag** — see quarantine rule in §5.
- **gold_leakage_event** — the quarantined ground-truth register: pattern code,
  dollar delta, systematic flag + cohort, detectability tier, pre/post injection
  values (full reversibility).
- Supporting: `dim_business_unit`, `fct_invoice_header`, `fct_payment`, `fct_sla_breach`, `fct_credit_memo`.

Full column-level spec (types, nullability, constraints, GE expectation per column) is
as the user specified in the build plan — carried forward verbatim into the
implementation plan's task breakdown rather than duplicated here.

## 4. Pipeline Steps

0. **Repo/runtime skeleton** — directory tree above, `uv` env, pinned deps.
1. **Portfolio construction** — parse real counterparty names out of CUAD (via HF
   `datasets`, `theatticusproject/cuad-qa`) instead of Faker; 510 masters, ~4,200
   subscriptions, 6 business units, 3 currencies, 42-month period. Deterministic named
   child-RNG streams (`child_rng(name)` keyed off a single root seed) so adding a new
   generator never shifts another module's draws.
2. **Gold contract terms** — the 8 term types; 4 map to real CUAD annotations, 4
   (payment terms, escalation, discount, SLA) require new gold labels: label 200
   contracts, double-label 50 ≥48h apart, report Cohen's κ (target ≥0.80) and
   exact-match rate, publish `labeling_protocol.md`, version the gold set.
3. **Deterministic rating engine** — generate the leakage-free ledger first; escalation
   compounding off real FRED CPI/PPI series with caps/floors as hard constraints;
   committed-base + overage at contracted rates; tiered discounts capped at contract
   max; SLA credits keyed strictly off an `fct_sla_breach` fact (so an uncaused credit
   is structurally impossible pre-injection). Decimal arithmetic, banker's rounding.
4. **Legitimate-deviation layer** — ~13% of lines get an innocent-but-suspicious
   shape (proration, approved off-tier discounts, goodwill credits, negotiated
   term extensions, FX rounding, billing-run timing shifts, genuine tier upgrades),
   each carrying a justification key. This volume must exceed injected leakage
   (~3%) to make the eventual detection problem realistic.
5. **Five leakage injectors** (strategy pattern, `LeakageInjector` ABC + registry,
   entity-clustered — not i.i.d. — selection so the Phase 4 hypothesis test is
   meaningful):
   - P01 Missed escalation (~3.2% eligible lines, 65% systematic)
   - P02 Discount abuse (~2.4%, 78% systematic, rep-clustered)
   - P03 SLA credit error (~2.8% of credit lines, 40% systematic)
   - P04 Payment-term drift (~3.9% of invoices, 70% systematic)
   - P05 Unbilled overage / rate mismatch (~2.1%, 55% systematic)

   Each event tagged with a **detectability tier** (T1 deterministic / T2 statistical /
   T3 below-noise-floor-by-design), aggregating to a published recall ceiling (~0.93)
   committed to the repo *before* any detector is built.
6. **Write to Delta** (partitioned by year/business unit) + a content-hash
   **reproducibility manifest** (root seed, scenario hash, code hash, reference-data
   hashes, per-table hashes, row/control-total counts) that CI regenerates from and
   diffs against.

## 5. Validation & Acceptance Gates

Full join register (J1–J10) enforcing referential integrity, cardinality, and
temporal-join correctness (J8 as-of join against SCD-2 terms is the highest-risk one —
must assert single-match, not just non-null).

Acceptance gates G1–G14, all must pass for Phase 1 to be "done":
byte reproducibility, clean-world tie-out to $0.00, control totals, injection rate/value
accuracy within CI bounds, no unintended double-injection, Benford conformity, escalation
realism vs. real FRED YoY (KS test), seasonality realism vs. EDGAR sector curves,
payment-latency Weibull fit vs. sector DSO benchmarks, **adversarial separability**
(a throwaway LightGBM must NOT exceed ROC-AUC 0.90 on the leakage label — if it does,
the synthetic data leaks its own answer via an artifact and must be fixed), ground-truth
referential integrity (zero orphan events, full reversibility), quarantine enforcement
(CI greps the detection package for `gold_leakage_event` and fails the build if found),
and a completed datasheet.

Known failure modes and their designed-in mitigations (label leakage via round-number
tells, injection collisions, i.i.d. injection defeating the hypothesis test, SCD-2
overlap fan-out, non-determinism, currency drift, unrealistic leakage magnitude,
unpublished ceiling) are exactly as catalogued in the user's build plan and carry
forward into the implementation plan's test list.

## 6. Hero Artifact

`reports/phase1_ground_truth_certification.html` — self-contained, versioned, rebuilt
every run: provenance panel, realism test panel (G7–G10 with p-values + overlay plots),
ground-truth register summary, detectability-ceiling waterfall, adversarial
separability (ROC + feature importances), reproducibility certificate. Linked from the
top of the README.

Secondary artifact: `datasheet.md` (Datasheets for Datasets, Gebru et al.).

## 7. Explicit Stack Rejections (this phase)

Not used, and why: **Spark/Databricks** (5.4M rows is negative value on Spark
locally — Polars/DuckDB is correct and faster); **dbt** (transforms, nothing to
transform yet — Phase 3); **MLflow** (nothing to track yet — Phase 4); **LangChain/
GPT-4** (Track B never touches an LLM by design); **Prophet/XGBoost/SHAP** (Phases
4–5, except the throwaway G11 LightGBM which is a test not a model); **DVC/LakeFS**
(seed + manifest + content hashes already give byte-reproducibility for free).

Added beyond the user's original stated stack, because the design needs them:
Pydantic v2 + OmegaConf (declarative, hashable scenario config), scipy.stats +
statsmodels (distributional realism testing — GE alone can't do this), Hypothesis
(property-based fuzzing of the rating engine's invariants), a hand-rolled content-hash
manifest (~80 lines, the G1 gate), a Datasheet for Datasets, and `decimal.Decimal` +
banker's rounding at all money boundaries.

**Databricks correction:** Community Edition is retired; Free Edition is
serverless-only with quotas. Do not generate there. Generation stays local
(WSL/Polars/Delta) as the canonical, always-runnable path (`make generate && make
certify` must work with no cloud account). Registering the generated Delta tables into
Unity Catalog on Free Edition is a valid **Phase 3** governance showcase, not part of
this phase.

## 8. Effort Estimate

~12.5 focused days across: reference ingestion (1.0), portfolio + CUAD parsing +
gold terms schema (1.5), rating engine + $0.00 tie-out (2.5 — the single largest
schedule risk; do not proceed to injection until this is exactly zero), legitimate-
deviation layer (1.0), five injectors + ground-truth register (2.0), GE suites + join
register + tie-out controls (1.5), fidelity/separability/certification report (2.0),
manifest/CI/datasheet/docs (1.0).

## 9. Out of Scope (deferred to later phases)

RAG extraction from CUAD clauses (Phase 2), dbt/Delta transforms beyond the bronze
write (Phase 3), Isolation Forest / gradient-boosted detection + SHAP + hypothesis
testing (Phase 4), forecasting (Phase 5), USAspending.gov real-data upgrade path
(possible Phase 8), any dashboard/UI, any live system integration.
