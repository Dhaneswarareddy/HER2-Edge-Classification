# Complete Missing Metrics Extraction and Independent Verification — HER2-Edge-Classification

**Audit date:** 9 December 2026  
**Repository:** `Dhaneswarareddy/HER2-Edge-Classification`  
**Audit branch:** `missing-metrics-audit-20261209`

## Executive result

The repository contains considerably more evidence than the preliminary summary. This audit has assembled a traceable metrics package covering the grouped BCI runs, ablation/resolution runs, external evaluation, calibration, selective prediction, clinical risk, robustness, few-shot adaptation, quantisation and edge deployment.

The grouped BCI package contains **52 run/split records**, **208 classwise records**, and **52 validation/test confusion matrices** across the 26 available run variants (including the ablation and resolution experiments). A further **13 external confusion matrices** are exported separately.

## 1. Metrics directly stored in repository artifacts

- In-domain summary metrics: `results/runs/*/summary.json` and the experiment-specific summary JSONs.
- Probability/calibration: ECE, NLL, Brier, temperature, accuracy and mean confidence for all 20 BCI runs in `experiments_v2/02_uncertainty/outputs/bci_calibration_all_runs.csv`; selected reliability-bin tables in `reliability_curves.csv`.
- External raw-model aggregate metrics, AUROCs, prediction shares and filename-run intervals in `final_reports/tables/external_recomputed.csv`.
- External raw/HARMONISE/AdaBN/AdaBN-p99 test metrics and clinical counts in `experiments_v2/05_adabn/outputs/summary_test.csv`; development-subset results are in `summary_dev.csv`.
- Clinical-risk taxonomy, denominators, counts, rates and costs in `experiments_v2/01_clinical_risk/outputs/risk_table_all.csv`.
- Selective prediction, robustness, few-shot, paired-effect, AdaBN comparison, deployment latency, quantisation accuracy and phone-power tables in their respective experiment output directories.

## 2. Metrics independently recalculated from stored confusion matrices

The audit recalculated:
- Per-class precision, recall, F1 and one-vs-rest specificity.
- Macro and support-weighted precision, recall and F1.
- Multiclass Matthews correlation coefficient.
- Quadratic weighted kappa and ordinal mean absolute error.
- Off-by-one and off-by-two-or-more error rates.

All 52 matrices were checked for row-support total and diagonal accuracy. For the selected 448 px EfficientNetV2B0 test matrix, support is 36/173/323/226 (758 total), diagonal is 739, and 739/758 equals the reported 0.97493404 accuracy. Independently recalculated QWK matched the saved summary to a maximum absolute difference of 1.11e-16; MAE matched exactly.

The macro ROC-AUC column is retained from the saved summaries. It was not independently recalculated from raw probability arrays.

## 3. Important corrections and distinctions

1. **Do not mix split protocols.** The grouped BCI split is 3,388/727/758 (train/val/test). The official split is 3,311/585/977. `results/metrics_all_official.csv` is not the grouped-split table. The older `results/metrics_all.csv` is not treated as authoritative.
2. **Primary model selection is validation-based.** The 448 px EfficientNetV2B0 primary model has validation accuracy/balanced accuracy/macro-F1/QWK of 0.95048/0.94495/0.95030/0.93450 and grouped-test values of 0.97493/0.97277/0.97063/0.95865.
3. **INT8 QWK was previously mislabeled.** 0.87049369 is the INT8 validation QWK; INT8 test QWK is 0.90747138. Test accuracy is 0.93271768 and test agreement with Keras is 0.94327177, below the stated 0.95 agreement gate.
4. **External results are exploratory.** The HER2-IHC-40x 1,847-tile test split was examined in earlier diagnostics. The repository's own helper code explicitly describes it as an exploratory second look, not an untouched blind test.
5. **Keep external checkpoints and subsets separate.** The 224 px EfficientNetV2B0 HARMONISE result must not be transferred to the 448 px checkpoint. The `R_all`/`R_eval` development-subset table is also distinct from the 1,847-tile external test table.
6. **Clinical rates have different denominators.** Positive-missed uses actual 3+ support; equivocal-missed and ISH-bypassed use actual 2+ support; false-positive and unnecessary-ISH use actual 0/1+ support; non-adjacent share uses all errors.
7. **Bootstrap units matter.** BCI clinical-risk and robustness intervals use 2,000 fragment-cluster draws (seed 2027). External filename-run groups are not slide IDs and produce optimistic intervals. No patient-level inference is supported.
8. **Deployment boundaries matter.** 10-Nov-2026 edge measurements are kept separate from older runs. Latency is network inference, not full end-to-end app latency. Phone power is whole-device; Raspberry Pi power was not measured.

## 4. Metrics not fully recalculated or not available

The binary prediction archives exist, but they were not independently decoded and re-run for probability-level calculations in this audit. Consequently, BCI calibration values, external AUROCs and selective-prediction values are source exports rather than newly recomputed outputs. BCI per-class ROC-AUC, mean confidence split by correct/incorrect predictions, and complete per-run reliability bins are not consolidated in the inspected outputs. External classwise metrics and confusion matrices are incomplete for some adaptation arms. Full per-draw few-shot outputs exist, but the audit package includes the by-k summary. Peak memory is not consistently reported across every device/model configuration, and Raspberry Pi power/energy is absent.

No patient-level or slide-level generalisation, reader study, prospective validation or clinical validation is established by these results. The model comparison uses one principal training seed per arm.

## 5. Deliverables

The `missing_metrics_audit/` directory contains the requested outputs:
- `complete_metrics.csv`, `classwise_metrics.csv`, `confusion_matrices.md`
- `probability_metrics.csv`, `confidence_intervals.csv`
- `external_metrics.csv`, `clinical_risk_metrics.csv`, `selective_prediction.csv`
- `robustness_metrics.csv`, `deployment_metrics.csv`
- `consistency_audit.md`, `MISSING_INFORMATION.md`

Additional source-backed tables/configurations are included for external confusion matrices, external adaptation/development, few-shot results, external selective prediction/calibration, quantisation, reliability curves, paired clinical costs, AdaBN intervals and phone power. The `*_part_*.csv/md` files preserve the batches used to assemble the combined grouped BCI outputs.

**Interpretation:** This is a repository-backed extraction and confusion-matrix recalculation, not a full reproduction of model inference or an independent clinical validation. Where raw probabilities or a complete resampling design were not re-run, the report explicitly preserves the source status rather than claiming independent verification.
