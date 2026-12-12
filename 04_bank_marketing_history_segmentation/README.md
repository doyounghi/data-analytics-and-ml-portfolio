# Bank Marketing: Who Gets the Next Call?

## Decision and results

A bank cannot call every prospect. This project asks who should get one of the available calls when staff time, cash, and contact limits all matter. It separates three questions that need different evidence: **Who subscribed historically? Which queue looks better under assumed economics? How would we test that queue in a real campaign?**

| Question | What the project found | What it does not show |
|---|---|---|
| Which score is worth carrying forward? | At 679 development shortlist slots, pooled logistic with a prior-contact flag captured **188** historical subscribers. A housing interaction captured 189; gradient boosting captured 173. The one extra historical positive did not justify the added interaction for this comparison. | An effect of calling or performance on the reserved final block. |
| Does optimization improve the call list? | Against value-greedy, MILP improved modeled net contribution by **6.2%–13.3%** across the six tight/base block-scenario cases and tied in all three expanded cases. Under base and expanded limits, probability-greedy projected more subscriptions, but less modeled net contribution. | Realized profit or superiority to an untested value-per-minute heuristic. |
| Would the gain hold in a campaign? | The synthetic randomized pilot compared MILP with value-greedy across **18 matched batch pairs** (5,644 assigned episodes). Estimated difference: **+EUR 0.71 net per assigned episode**, 95% CI **[-EUR 1.85, +EUR 3.27]**. | Real-world causal lift. Even in the simulation, that interval includes both gains and losses. |

**Recommendation:** Keep pooled logistic with the prior-contact flag as the development candidate. If contribution is the objective and time or cash is scarce, test MILP against value-greedy; when the contact cap dominates and both give the same result, prefer the simpler policy. Before a real pilot, validate margins, costs, and eligibility, define the smallest worthwhile gain, and power the experiment on independent batch pairs. Include a no-call arm if the question is whether calling itself creates incremental subscriptions.

The intended scoring point is before the first call. UCI records historical outcomes among contacted clients, not what those same clients would have done without outreach. The final 20% remains reserved and unscored in this workflow.

![Modeled net contribution gain from MILP versus value-greedy: 9.0% to 13.3% in tight, 6.2% to 6.7% in base, and ties in expanded.](assets/policy_tradeoff.png)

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
- Notebook 02 validates the source fingerprint and scores three later 5% development blocks within the 60%–80% region. It fits the base models on earlier rows and calibration maps on the intervening slice. It reads Notebook 01's split protocol and source checksum, then derives the three development folds without reading the saved row assignments.
- Compare ranking at equal capacity and probability quality with log loss, Brier score, and reliability plots. Report group counts and allocation; the earliest training set has 38 subscribers in 767 prior-contact records.
- The last 20% is not scored in the canonical notebooks. Notebook 00 described full-file outcomes, and an earlier Spyder demo scored the final block. Use a fresh campaign for independent confirmation.

## Folder map

```text
04_bank_marketing_history_segmentation/
|-- data/
|   |-- raw/          # Untouched source archive, documentation, and CSV
|   `-- processed/    # 02 scores, 03 economics and limits, 05 values, 06 call lists, and 08 assignments
|-- notebooks/       # Small analysis steps reviewed together
|-- reports/         # Split protocol, standalone 04 demo, and 05-08 diagnostic reports
|-- src/             # Spyder companion and reusable helpers
|-- requirements.txt # Python 3.14 direct dependency pins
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
| [04](notebooks/04_bayesian_evidence_updates.ipynb) | Update and rerank fictional follow-up cases with history-conditional Bayesian evidence. No real outcomes or scored holdout. | Implemented demo |
| [05](notebooks/05_expected_contact_value.ipynb) | Join 02 scores to 03 inputs by source row and block; compare probability and expected-value rankings. | Implemented demo |
| [06](notebooks/06_outreach_optimization.ipynb) | Choose feasible lists under staffing, cash, and contact limits with raw and recalibrated objectives. | Implemented demo |
| [07](notebooks/07_outreach_policy_comparison.ipynb) | Compare random, probability-ranked, value-ranked and optimized outreach under identical limits; stress contribution assumptions. | Implemented demo |
| [08](notebooks/08_randomized_policy_pilot.ipynb) | Simulate a matched-batch randomized pilot of MILP vs. value-greedy at equal capacity and analyze all assigned episodes. | Implemented demo |

## Development findings

- **01 baseline:** Validation AP was 0.159 (reference 0.118), ROC AUC was 0.586, and 10% capacity gave 20.66% precision and 1.75 times lift. In the largest validation probability bin, the mean prediction was 5.27% versus an observed rate of 11.73%.
- **02 comparison:** Across 679 shortlist slots, pooled logistic captured 183 historical subscribers without the flag, 188 with the flag, and 189 with the housing interaction. The boosting challenger captured 173, and the group-calibrated segmented model captured 185. These are development counts at the same budget, not subscriptions caused by outreach.
- **Provisional decision:** Use pooled logistic with the prior-contact flag as the simpler ranking candidate. Recalibration improved its log loss in two of three blocks without changing its shortlist. Validate probability estimates in a fresh campaign before relying on them for financial forecasts.

## From selected calls to business metrics

Notebook 07 evaluates all policies on one probability and cost basis within each case. The base scenario below pools the three disjoint development blocks. Total expected subscriptions sum the predicted probabilities of the selected episodes. Rates use the pooled totals, not the average of block ratios.

| Policy | Calls | Expected subscriptions | Expected subscription rate among calls | Spend per expected subscription | Modeled net contribution | Modeled net / call spend |
|---|---:|---:|---:|---:|---:|---:|
| Probability-greedy | 363 | 33.88 | 9.33% | EUR 37.25 | EUR 4,133 | 3.28x |
| Value-greedy | 380 | 28.31 | 7.45% | EUR 45.36 | EUR 6,824 | 5.31x |
| MILP | 436 | 31.33 | 7.19% | EUR 43.09 | EUR 7,262 | 5.38x |

These are scenario estimates, not incremental acquisitions, actual acquisition cost, or realized ROI. Notebook 08 answers a different question at the policy-assignment level and includes uncalled episodes. Its zero-uplift oracle contrast is already positive because chance baseline contribution imbalance outweighs extra call spend in the realized batches. The full-uplift oracle adds EUR 0.0682 per assigned episode relative to zero; spend is fixed across the sensitivity rows and is already included.

## Reproduce locally

1. Keep the project folder name shown above. From that folder, create a Python 3.14 environment and run `python -m pip install -r requirements.txt`. In VS Code, open the folder and select this interpreter as the notebook kernel. Spyder users can select the same interpreter for the companion scripts.
2. Download [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing). Open the original inner archive `bank.zip`, not `bank-additional.zip`, and place the unchanged `bank-full.csv` and `bank-names.txt` in `data/raw/`. The ZIP archives themselves are optional. Keep the tracked [source manifest](reports/source_manifest.json) for attribution and fingerprints.
3. Run **00, 01, then 02** in Jupyter from fresh kernels. Notebook 01 writes the split protocol; Notebook 02 writes the development scores and manifest required by Notebook 05. The [02 Spyder script](src/02_history_model_diagnostics.py) is diagnostic only and does not export those scores.
4. Run **03, 05, 06, 07, 08**, in that order. Use Jupyter or the corresponding Python files in [src/](src/). Notebook 03 provides the synthetic economics and limits. Notebook 05 attaches value to the scores; 06 chooses feasible lists; 07 compares policies; 08 runs the synthetic pilot.
5. Run **04 independently** after 01. The [Bayesian follow-up demo](notebooks/04_bayesian_evidence_updates.ipynb) writes its examples to `reports/` and feeds no later notebook.

### Lightweight repository check

Run `python tests/check_release.py` from this project folder. The same check runs on Bank Marketing pull requests and main-branch pushes. It verifies both READMEs' local links, the nine notebook files and their saved execution status, companion script syntax, and the chart file. It does not install modeling dependencies or run the notebooks.

After running Notebook 07, regenerate the chart with `python src/plot_policy_tradeoff.py`. This is the only exported asset intentionally checked in; the underlying local benchmark CSV is not published.

Generated handoffs stay local. If one is missing or a fingerprint does not match, rerun the upstream notebooks in order. Existing handoffs are not required to start.

Verification: on Windows, a clean local clone and a new Python 3.14.3 virtual environment passed a fresh requirements installation and pip check. All nine notebooks ran in fresh kernels without prior generated handoffs; all 34 regenerated files matched the reference copies byte for byte. This verifies the Windows setup, not a second operating system.

### Synthetic assumptions and decision scope

- **Economics baseline:** The principal, margin, servicing cost, contact cost and eligibility are fictional and generated independently of UCI fields. The economics scenario does not condition principal on balance or model existing-deposit cannibalization. The low-margin case in Notebook 07 is a separate stress test.
- **Capacity cases:** Tight stresses staff time (200 minutes / EUR 230 / 113-114 calls); base gives cash and time room to compete (600 minutes / EUR 450 / 226-227 calls); expanded has a binding contact cap in the benchmark (1,440 minutes / EUR 820 / 147 calls). Notebook 06 reports resource slack and re-solves with small capacity increases. Notebook 07 holds the limits fixed across policies and under lower contribution.
- **Evaluation:** 05–07 use the same 65%–80% development blocks; do not use 80%–100% to choose scenarios or tune policies. A later one-time model check, if done, must use a frozen specification and be reported as retrospective, not as evidence that calls caused subscriptions.

Cost, eligibility and capacity assumptions are synthetic and kept separate from the original data. A synthetic A/B test can demonstrate how to compare policies across all assigned records; it cannot establish real-world impact.
