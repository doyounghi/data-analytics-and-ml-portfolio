# Project 4 - Bank Marketing: contact history and campaign prioritization

**Status: In progress. Notebooks 00–03 are implemented and tested locally. Notebooks 04–08 are planned.**

## Project objective

Decide whom a bank should contact for a term-deposit campaign when staff time and outreach budget are limited. The project progresses from auditing the original UCI data to prediction, expected contribution and constrained outreach selection, then finishes with a policy A/B test demonstration.

The intended scoring point is before the first call of the current campaign. UCI shows who subscribed among historically contacted clients. It does not show which subscriptions a call caused, what an uncalled customer would have done, or actual campaign profit.

## Dataset and target

- Official source: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- Downloaded variant: the original `bank-full.csv` from `bank.zip`. Verified locally: 45,211 rows and 17 columns, comprising 16 source fields plus `y`.
- Do not substitute the sampled `bank.csv` or the different `bank-additional-full.csv` variant without reviewing the design.
- Outcome: `y`, whether the client subscribed to a term deposit. Encode `yes` as 1 and `no` as 0 after validating the values.
- Preserve the original downloaded archive, documentation, and CSV unchanged in `data/raw/`. Record their source, retrieval date, file sizes, and hashes when downloaded.

## Data saved locally

Downloaded from the official UCI repository on 2026-11-07:

- `data/raw/bank_marketing_uci_original.zip`: untouched UCI download, containing the original and additional variant archives.
- `data/raw/bank.zip`: untouched original-variant archive.
- `data/raw/bank-full.csv`: full original dataset, extracted unchanged.
- `data/raw/bank-names.txt`: official original-variant description and data dictionary, extracted unchanged.
- `reports/source_manifest.json`: source URLs, attribution, retrieval time, file sizes, SHA-256 hashes, and basic validation results.

Read the CSV with a **semicolon delimiter** (`sep=";"` in pandas). Basic checks found 39,922 `no` and 5,289 `yes` values in `y`; the history groups contain 36,954 rows with `previous == 0` and 8,257 with `previous > 0`. No invalid or missing `previous` values or mismatches between `previous == 0` and `pdays == -1` were found. These checks do not replace a full data-quality review.

The bundled dictionary documents date ordering from May 2008 through November 2010. Source row order has been preserved. The CSV lacks full timestamps and customer IDs, so exact chronology and repeat-client separation cannot be independently reconstructed from those identifiers.

The sampled `bank.csv` and different `bank-additional` variant have not been extracted. Use `bank-full.csv` for this project. UCI lists the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribution is retained in the source manifest and original dictionary.

## Contact-history segments

Use `previous`, the number of contacts before this campaign:

- **No prior-campaign contact history:** `previous == 0`.
- **Prior-campaign contact history:** `previous > 0`.

These are contact-history segments, not new versus existing bank customers. Check consistency with `pdays` and `poutcome`; retain the distinction between no prior contact, missing information, and an unknown prior outcome. Do not recode `poutcome="unknown"` as `failure`: an unknown prior outcome is distinct from a recorded failure and from no prior contact. Review invalid or missing `previous` values before assigning segments.

## What Notebook 02 compares

1. **Pooled logistic models:** common client features only, the same features plus a prior-contact flag, and a version with one history-by-housing interaction.
2. **Separate logistic models:** one fit per contact-history group. Compare raw scores, one shared calibration map, and separate calibration maps on the same combined call list.
3. **Gradient boosting challenger:** use the common features and prior-contact flag. Random Forest and XGBoost are not part of the current comparison.

The history feature is derived from **previous > 0**. The current models do not use the prior-outcome field or prior-contact recency.

## Prediction timing and leakage checks

The initial common-feature candidates are `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, and `loan`. Confirm when each was recorded before treating it as available at the decision point.

Exclude the final/current-campaign call fields `day`, `month`, `duration`, `campaign`, and `contact` from the pre-first-call feature set. The recorded last-contact date, duration, accumulated contact count, and contact type do not establish what was available before the campaign's first call.

Exclude `pdays` from the primary models across all three approaches. Its reference date is not established as the start of the current campaign, so do not assume the recorded interval was available before the first call. Any later use belongs in a separately justified sensitivity analysis after timing review. Other history fields also need timing review; keep any unresolved field out of the primary feature set.

The retrospective record may not reconstruct a true pre-first-call snapshot. If timing cannot be established, narrow the claim to a leakage-aware retrospective comparison rather than presenting the model as deployment-ready.

## Evaluation design

- Notebook 01 documents the original source order and freezes a 60% training / 20% development / 20% reserved split. File order is a proxy for time; it does not establish exact decision timestamps or customer separation.
- Notebook 02 validates the source fingerprint and scores three later 5% development blocks within the 60%–80% region. It fits the base models on earlier rows and calibration maps on the intervening slice. It recreates these boundaries from source order rather than consuming the saved assignments.
- Compare ranking at equal capacity and probability quality with log loss, Brier score, and reliability plots. Report group counts and allocation; the earliest training set has 38 subscribers in 767 prior-contact records.
- The last 20% is not scored in the canonical notebooks. Notebook 00 described full-file outcomes, and an earlier Spyder demo scored the final block. Use a fresh campaign for independent confirmation.

## Possible wrap-up: contact-count analysis

After the primary model comparison, optionally summarize observed subscription rates by current-campaign contact count (`campaign`), with group sizes. Keep this descriptive and separate from the pre-first-call models: contact counts reflect the campaign process and stopping decisions, so this analysis cannot establish the effect of an extra call or an optimal number of calls. `campaign` remains excluded from the primary models.

## Folder map

```text
04_bank_marketing_history_segmentation/
|-- data/
|   |-- raw/          # Untouched source archive, documentation, and CSV
|   `-- processed/    # Generated synthetic inputs and provenance
|-- notebooks/       # Small analysis steps reviewed together
|-- reports/         # Data review, evaluation outputs, and conclusions
|-- src/             # Spyder companion and reusable helpers
|-- .gitignore
`-- README.md
```

## Notebook roadmap

| Notebook | Stage and handoff | Status |
|---|---|---|
| [00](notebooks/00_data_understanding_and_validation.ipynb) | Audit the raw data, define the observation and target, and document eligible features and timing limits. No rows are changed or exported. | Implemented |
| [01](notebooks/01_chronological_split_and_logistic_baseline.ipynb) | Freeze source-order splits and establish the pooled common-feature logistic benchmark. | Implemented |
| [02](notebooks/02_history_model_diagnostics.ipynb) | Compare history models and a boosting challenger, diagnose calibration, and demonstrate decision sensitivity. | Implemented |
| [03](notebooks/03_synthetic_campaign_inputs.ipynb) | Generate reproducible synthetic deposit economics, outreach costs, eligibility and staffing limits with provenance labels. | Implemented |
| 04 | Demonstrate Bayesian score updates from synthetic attempt-level evidence. Build after the core economics and decision workflow. | Planned extension |
| 05 | Convert probabilities and assumptions into expected net contribution per contact. | Planned |
| 06 | Use binary integer linear programming to choose contacts under budget, staffing and eligibility limits. | Planned |
| 07 | Benchmark outreach policies under equal constraints and check sensitivity to assumptions. | Planned |
| 08 | Finish with a synthetic randomized policy A/B test or pilot design, comparing the optimized and existing policies at equal capacity. | Planned |

## Development findings

- **01 baseline:** Validation AP was 0.159 (reference 0.118), ROC AUC was 0.586, and 10% capacity gave 20.66% precision and 1.75 times lift. In the largest validation probability bin, the mean prediction was 5.27% versus an observed rate of 11.73%.
- **02 comparison:** Across 679 shortlist slots, pooled logistic captured 183 historical subscribers without the flag, 188 with the flag, and 189 with the housing interaction. The boosting challenger captured 173, and the group-calibrated segmented model captured 185. These are development counts at the same budget, not subscriptions caused by outreach.
- **Provisional decision:** Use pooled logistic with the prior-contact flag as the simpler ranking candidate. Recalibration improved its log loss in two of three blocks without changing its shortlist. Validate probability estimates in a fresh campaign before relying on them for financial forecasts.

## Reproduce locally

1. Put the unchanged original UCI CSV and dictionary under data/raw/ and retain the source manifest under reports/.
2. Select the existing portfolio Python environment, open 00 and 01, and run all cells in order. Notebook 00 displays recorded source hashes; 01 verifies the CSV fingerprint and writes split and baseline-validation reports under reports/.
3. Run 02 in Jupyter, or run the [Spyder companion](src/02_history_model_diagnostics.py) from the project directory. Its two figures and result tables are produced on execution. Set CSV_PATH if the raw file is elsewhere.

4. Run 03 in Jupyter or open its [Spyder companion](src/03_synthetic_campaign_inputs.py). It writes two synthetic input tables and their provenance manifest under data/processed/; no source rows or labels are modified.

### Synthetic assumptions and decision scope

- **Economics baseline:** The principal, margin, servicing cost, contact cost and eligibility are fictional and generated independently of UCI fields. This deliberately narrows the original blueprint: no balance-conditioned principal and no existing-deposit cannibalization. Both can be tested later as explicitly labeled synthetic sensitivity cases using only pre-call information.
- **Capacity cases:** Tight is staff-limited (200 minutes / €230 / 113–114 calls); base trades off cash and staff (600 minutes / €450 / 226–227 calls); expanded has a reachable contact cap (1,440 minutes / €820 / 147 calls). These describe feasible capacity, not results from solving. Notebook 06 should report resource slack and re-solve without each constraint; Notebook 07 should compare policies under the same limits.
- **Evaluation:** 05–07 use the same 65%–80% development blocks; do not use 80%–100% to choose scenarios or tune policies. A later one-time model check, if done, must use a frozen specification and be reported as retrospective, not as evidence that calls caused subscriptions.

Cost, eligibility and capacity assumptions are synthetic and kept separate from the original data. A synthetic A/B test can demonstrate how to compare policies across all assigned records; it cannot establish real-world impact.
