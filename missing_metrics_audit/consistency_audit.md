# Consistency audit — HER2-Edge-Classification

Audit date: 2026-12-09. Scope: repository artifacts on the audit branch's base commit (main at `f6ac838b68cab50d0c61b4aa3b340f00851e1d2e`). All values below retain their experiment/split labels.

## 1. Split and source-of-truth distinctions

| Dataset/protocol | Train | Validation | Test | Canonical evidence |
|---|---:|---:|---:|---|
| BCI grouped split | 3,388 | 727 | 758 | `final_reports/tables/split_checks.json`, `splits/split_manifest_grouped.csv` |
| BCI official split | 3,311 | 585 | 977 | `final_reports/tables/split_checks.json`, `splits/split_manifest_official.csv` |
| FYP2 synthetic split | 1,680 | 360 | 360 | `final_reports/tables/split_checks.json` |

Do not compare a 977-tile official-test score with a 758-tile grouped-test score as if they were the same evaluation. The main FYP3 model-selection results use the **grouped split**. `results/metrics_all_official.csv` is a separate official-split table; it is not the grouped-split master. The older `results/metrics_all.csv` is not used as the authoritative final source; grouped values are cross-checked against `results/runs/*/summary.json` and `final_reports/tables/recomputed_metrics_all_runs.csv`.

## 2. Primary BCI model and matrix verification

The primary model is `EfficientNetV2B0__ce__hires` (448 px, CE; 5,924,436 parameters). Selection was made using validation QWK, not test performance.

- Validation: accuracy 0.95048143; balanced accuracy 0.94495282; macro-F1 0.95030457; QWK 0.93450254.
- Grouped test: accuracy 0.97493404; balanced accuracy 0.97276501; macro-F1 0.97062927; QWK 0.95865104.
- Test confusion matrix support is 36, 173, 323, 226 (total 758); diagonal is 739, giving 739/758 = 0.97493404. The stored matrix and summary accuracy agree.
- Every BCI grouped confusion matrix in `confusion_matrices.md` was checked for row-support total and diagonal accuracy. The combined metrics table has 52 run/split rows.

## 3. Metrics independently recalculated from confusion matrices

For all 52 grouped BCI/ablation/resolution run-split rows in `complete_metrics.csv` and all 208 class rows in `classwise_metrics.csv`:

- Per-class precision, recall, F1 and one-vs-rest specificity were calculated from the saved confusion matrices.
- Macro precision/recall/F1 and support-weighted precision/recall/F1 were calculated from those classwise values. Macro recall equals balanced accuracy; support-weighted recall equals accuracy.
- Multiclass MCC was calculated from the confusion matrix.
- QWK and MAE were independently recalculated from ordinal confusion counts. Maximum absolute QWK difference from the saved summary values was 1.11e-16; MAE difference was 0.
- Off-by-one and off-by-two-or-more rates were recalculated using absolute class-index distance of exactly 1 and at least 2, respectively.

Macro ROC-AUC values in `complete_metrics.csv` are carried from the run summaries, not recalculated from probability arrays. Probability-derived metrics are separately sourced in `probability_metrics.csv`.

## 4. Quantisation correction

`experiments_v2/08_edge/outputs/precision_accuracy.csv` separates validation and test metrics. The INT8 QWK value **0.87049369 is validation QWK**, not test QWK. The corresponding INT8 test QWK is **0.90747138**.

| Precision | Test accuracy | Test balanced accuracy | Test macro-F1 | Test QWK | Test agreement with Keras |
|---|---:|---:|---:|---:|---:|
| FP32 | 0.97493404 | 0.97276501 | 0.97062927 | 0.95865104 | 1.0000 |
| FP16 | 0.97493404 | 0.97276501 | 0.97062927 | 0.95865104 | 1.0000 |
| INT8 | 0.93271768 | 0.93193113 | 0.92202288 | 0.90747138 | 0.94327177 |

Thus the prior preliminary summary's INT8 test QWK of 0.8705 mislabelled the **validation** QWK. INT8 still does not meet the stated 0.95 prediction-agreement gate.

## 5. External dataset: keep checkpoints and subsets separate

The external HER2-IHC-40x test split contains 1,847 tiles from 21 slides and was examined in earlier diagnostics. The repository's `experiments_v2/v2lib.py` explicitly calls it an exploratory second look, not an untouched blind test. Do not claim clinical validation or slide/patient-level generalisation.

For the 224 px `EfficientNetV2B0__ce` in `experiments_v2/05_adabn/outputs/summary_test.csv`:
- Raw: accuracy 0.44829453, balanced accuracy 0.30079790, macro-F1 0.23468051, QWK 0.10807458.
- HARMONISE/stain-p99: accuracy 0.57065512, balanced accuracy 0.50322155, macro-F1 0.44832452, QWK 0.59255126.
- AdaBN: accuracy 0.68327017, balanced accuracy 0.52159458, macro-F1 0.52118809, QWK 0.70368799.
- AdaBN-p99: accuracy 0.66973470, balanced accuracy 0.48585160, macro-F1 0.47934717, QWK 0.70217654.

The 448 px `EfficientNetV2B0__ce__hires` is a different checkpoint and has a different response to stain-p99: raw accuracy 0.43530049 / balanced accuracy 0.29005190 / macro-F1 0.31774538 / QWK 0.43234482; stain-p99 accuracy 0.10395236 / balanced accuracy 0.18641998 / macro-F1 0.10815362 / QWK -0.15473570. Its AdaBN arm is recorded separately in the same source table. Do not transfer the 224 px model's HARMONISE result to the 448 px model.

`experiments_v2/05_adabn/outputs/summary_dev.csv` reports separate development subsets `R_all` and `R_eval`. These are not the 1,847-tile external test table above. For example, 448 px E2B0 AdaBN on R_eval is accuracy 0.48626145 / balanced accuracy 0.39425389 / macro-F1 0.39467386 / QWK 0.53030448. This does not contradict the 1,847-tile external test result; it is a different subset/protocol.

## 6. Clinical-risk denominator rules

The script `experiments_v2/01_clinical_risk/run_clinical_risk.py` defines each rate explicitly:
- Positive missed: actual 3+ predicted 0/1+; denominator = all actual 3+.
- Equivocal missed: actual 2+ predicted 0/1+; denominator = all actual 2+.
- ISH bypassed: actual 2+ predicted 3+; denominator = all actual 2+.
- False positive: actual 0/1+ predicted 3+; denominator = all actual 0 and 1+.
- Unnecessary ISH: actual 0/1+ predicted 2+; denominator = all actual 0 and 1+.
- Positive undercalled: actual 3+ predicted 2+; denominator = all actual 3+.
- Non-adjacent share of errors: non-adjacent mistakes divided by all mistakes (not by class support).

Workflow costs S0–S3 are explicitly illustrative. Nominal S2 weights are c_low=1, c_extra_ish=2, c_under=2, c_bypass=4, c_miss_ish=6, c_fp=8, c_fn=10. They are not clinically validated utilities and must not be presented as patient-level risk or a treatment recommendation.

## 7. Confidence intervals and resampling

- Clinical-risk and robustness scripts specify 2,000 bootstrap draws, fixed seed 2027, with BCI fragment-cluster resampling.
- The shared helper `experiments_v2/v2lib.py` confirms that external filename-run groups are consecutive filename-number runs within a score, **not slide IDs**. External intervals using these groups are optimistic and cannot be described as slide-cluster confidence intervals.
- The uncertainty script specifies 2,000 fragment-cluster draws for BCI selective-prediction accuracy-gain intervals. External selective-prediction rows do not have these CIs.
- `confidence_intervals.csv` preserves the paired effects and intervals as stored in `final_reports/tables/paired_effects.csv`; no bootstrap procedure is inferred for that table in this audit.

## 8. Deployment and measurement boundaries

- The 10-Nov-2026 edge tables are the current device measurements; older benchmark CSVs are retained separately and must not be averaged with them.
- The edge latency table reports network inference latency, not a full end-to-end user-perceived time including image acquisition/decode/resize.
- Quantisation accuracy and Keras agreement are in `quantization_metrics.csv`; device latency is in `deployment_metrics.csv`; phone power is in `phone_power_summary.json`.
- Phone power is whole-device/battery-gauge measurement, not CPU-only power. Raspberry Pi power was not measured.

## 9. Interpretation boundaries

The dataset unit is tile/fragment; these results do not establish patient-level or slide-level generalisation. There is one principal training seed per arm in the model comparisons. No reader study, prospective study, or clinical validation is evidenced by these artifacts.
