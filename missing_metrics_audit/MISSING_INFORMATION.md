# Missing information and limits of reconstruction

This file distinguishes information absent from the repository from information present but not independently recomputed in this audit.

## A. Present and extracted

- Grouped BCI validation/test confusion matrices for all 26 run variants (52 split matrices) are in `confusion_matrices.md`.
- Confusion-derived metrics (macro/weighted precision, recall and F1; classwise precision/recall/F1/specificity; MCC; QWK; MAE; off-by-one and off-by-two rates) are in `complete_metrics.csv` and `classwise_metrics.csv`.
- Repository calibration metrics (ECE, NLL/log loss, Brier, temperature, accuracy, mean confidence) are in `probability_metrics.csv`.
- External raw model aggregate metrics and prediction shares are in `external_metrics.csv`; saved external confusion matrices are in `external_confusion_matrices.md`.
- External HARMONISE/AdaBN, development-subset, and few-shot summary tables are in `external_adaptation_metrics.csv`, `external_development_metrics.csv`, and `fewshot_metrics.csv`.
- Clinical taxonomy counts/rates/costs, BCI selective prediction, external selective prediction, robustness, paired intervals, deployment latency, quantisation accuracy, reliability curves and phone power have source-backed exports.

## B. Not independently recomputed from raw probability archives

Prediction archives (`.npz`) exist in the repository, including all primary `results/runs/*/predictions.npz` and experiment-specific archives. In this audit, the binary archives were not decoded and reloaded for an independent probability-level re-run. Therefore:
- BCI ECE, NLL/log loss, Brier, temperature scaling and mean confidence in `probability_metrics.csv` are copied from `experiments_v2/02_uncertainty/outputs/bci_calibration_all_runs.csv`, not recalculated here.
- External probability metrics and AUROCs in `external_metrics.csv` are copied from `final_reports/tables/external_recomputed.csv`.
- Macro ROC-AUC in `complete_metrics.csv` is taken from each `summary.json`; it was not recomputed from probability scores.
- Error-detection AUROC and selective prediction tables are source exports, not independently regenerated from probabilities.
- Mean confidence of correct versus incorrect predictions is not reported in the extracted calibration CSV. It may be calculable from probability archives, but remains unverified in this audit.
- The full 15-bin reliability-bin table exists only for the selected curves written to `experiments_v2/02_uncertainty/outputs/reliability_curves.csv`; complete bin-level outputs for every run are not present in the extracted artifact set.

## C. Metrics not available as complete, comparable outputs

- BCI per-class ROC-AUC for every model/split is not in the run summaries; only macro OvR AUC is stored there. It requires the probability arrays.
- A complete external classwise precision/recall/F1/specificity table for every raw, HARMONISE, AdaBN and AdaBN-p99 checkpoint is not provided as one consolidated file. Some recalls, precision_2+, error counts, raw confusion matrices and aggregate scores are present, but not every classwise field for every arm.
- External confusion matrices are stored for 13 raw-model cases in `final_reports/tables/external_confusions.json`; AdaBN matrices are embedded in experiment JSON/prediction outputs or not surfaced in the consolidated table, and were not exhaustively extracted here.
- Full per-draw few-shot results are in `experiments_v2/06_fewshot/outputs/final_results.csv`; this audit copied the by-k summary (mean, SD, min, max), not every draw into the main CSV.
- Not every metric in the requested interval list has a 95% CI. In particular, per-model confidence intervals for all BCI metrics are not supplied in the grouped recomputation table. Do not manufacture them.
- Peak RAM for every device/model/precision combination is not consistently recorded in the current 10-Nov benchmark table.
- Raspberry Pi power and energy per inference are absent; do not estimate them from latency or phone power.
- CPU temperature/throttling evidence is not consistently available across all Android devices. Pi temperature/throttling observations are not a substitute for Android thermal data.
- Training histories exist for many runs, but a complete comparable epoch-by-epoch training-history export was not generated as a deliverable here.

## D. Generalisation and validation boundaries

- The external HER2-IHC-40x test split was previously examined. Its scores, HARMONISE/AdaBN results and few-shot adaptation are exploratory second-look results, not blind external validation.
- External filename-run bootstrap groups are not slide IDs; their intervals are optimistic and cannot support slide-level claims.
- BCI grouping is fragment-based, not patient-based. No patient identifiers or patient-level evaluation are provided.
- There is no reader study, prospective validation, or clinical utility validation in the inspected evidence.
- The main model comparisons use one seed per training arm; multi-seed mean/SD and robust between-seed uncertainty are not available.

## E. File-by-file source map

| Audit output | Primary repository source |
|---|---|
| `complete_metrics.csv` | `results/runs/*/summary.json`; ablation/resolution summaries; recalculated from saved confusion matrices |
| `classwise_metrics.csv` | Same confusion matrices; one-vs-rest calculations |
| `confusion_matrices.md` | Same run summaries |
| `external_confusion_matrices.md` | `final_reports/tables/external_confusions.json` |
| `probability_metrics.csv` | `experiments_v2/02_uncertainty/outputs/bci_calibration_all_runs.csv` |
| `confidence_intervals.csv` | `final_reports/tables/paired_effects.csv` |
| `external_metrics.csv` | `final_reports/tables/external_recomputed.csv` |
| `clinical_risk_metrics.csv` | `experiments_v2/01_clinical_risk/outputs/risk_table_all.csv` |
| `selective_prediction.csv` | `experiments_v2/02_uncertainty/outputs/bci_selective_prediction_all_runs.csv` |
| `external_selective_prediction.csv` | `experiments_v2/02_uncertainty/outputs/external_selective_prediction_test.csv` |
| `robustness_metrics.csv` | `experiments_v2/04_robustness/outputs/robustness_results.csv` |
| `deployment_metrics.csv` | `experiments_v2/08_edge/outputs/edge_latency_table.csv` |
| `quantization_metrics.csv` | `experiments_v2/08_edge/outputs/precision_accuracy.csv` |
| `fewshot_metrics.csv` | `experiments_v2/06_fewshot/outputs/final_summary_by_k.csv` |
| `external_adaptation_metrics.csv` | `experiments_v2/05_adabn/outputs/summary_test.csv` |
| `external_development_metrics.csv` | `experiments_v2/05_adabn/outputs/summary_dev.csv` |
| `phone_power_summary.json` | `experiments_v2/10_power/outputs/phone_power_summary.json` |
