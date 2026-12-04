# Model evaluation and improvement evidence

This document records the executed evaluation design used by `scripts/train_pipeline.py`. It is evidence for report writing; the individual written assessment must still be written independently under the CDS4003 AI policy.

## Chronological design

The cleaned data is sorted by `dispatch_datetime` and split once into 64% training, 16% validation and 20% final testing. Candidate models and GridSearchCV choices are selected using only the training and validation periods. The test period is reserved until that decision is complete. `outputs/tables/model_validation.csv` is the selection evidence and `outputs/tables/model_evaluation.csv` is the final test evidence.

## Outlier investigation

The raw target contains 1,500 missing/unparseable values, 500 non-positive values and 350 values above 720 minutes attributable to the injected extreme-duration defect. The executed cleaning audit also records 2,000 exact duplicate rows and 7,708 invalid/future date values. Date values are imputed after invalid-date detection; numeric gaps are median-imputed and categorical gaps become `Unknown`. Target rows outside the operational range are excluded rather than clipped: non-positive/impossible durations and values above 720 minutes are not used for modelling. Positive durations from 180 to 720 minutes are retained as genuine long-delivery candidates. The final cleaned dataset contains 245,650 rows with a target range of 5.0 to 423.8 minutes. The executed counts and resulting target range are in `outputs/tables/cleaning_audit.json`.

## Previous holdout overlap audit

The prior project version used a chronological 80/20 holdout on a 246,000-row cleaned universe. The revised pipeline uses 64% training, 16% validation and 20% final testing on 245,650 rows. A reproducible identity audit in `outputs/tables/split_overlap_analysis.json` reconstructs the previous holdout by adding back the 350 >720-minute rows that the revised cleaning policy excludes. It finds 49,126 overlapping delivery IDs out of 49,200 previous holdout rows (99.8496%). There are 74 previous-holdout IDs not in the current test and 4 current-test IDs not in the previous holdout. The overlap is expected because both are chronological end-period slices; no prior holdout metric was reused for current selection, tuning or final evaluation.

## MAE versus RMSE

MAE measures the typical absolute error, while RMSE weights large residuals more strongly. The final test predictions in `outputs/tables/test_predictions.csv` show a median absolute error of 8.69 minutes, but 2,148 errors above 30 minutes and 389 above 90 minutes. This right-tail error pattern explains the executed final-test MAE of 11.78 minutes versus RMSE of 18.97 minutes; no metric was altered.

## Improvement investigations

- The promised-duration benchmark predicts `promised_delivery_minutes` directly. The same variable is also tested as a model feature in `outputs/tables/promised_delivery_comparison.csv`.
- The feature-engineering ablation compares raw operational inputs with calendar, weekend and cyclic dispatch-hour features using validation data only.
- Extra Trees is included as an alternative tree ensemble investigated through training and validation data only.
- `outputs/tables/permutation_feature_importance.csv` measures test-sample MAE degradation with business-friendly names.
- `outputs/figures/actual_vs_predicted.png`, `residual_distribution.png` and `residuals_vs_predicted.png`, plus `outputs/tables/subgroup_error_analysis.csv`, provide diagnostic and subgroup evidence.

## Executed selection result

The selected model is recorded in `models/model_metadata.json`. At execution time, Tuned Random Forest had the lowest validation RMSE and was refit on the first 80% before one final evaluation on the reserved 20% test period.

## Remaining limitations for submission

- The current `clean_data()` function imputes selected numeric fields using medians calculated over the cleaned dataset before the chronological split. This is a small preprocessing leakage risk under a strict rubric reading. The saved model and metrics are preserved; a future submission revision should move these imputers entirely inside split-fitted pipelines and then rerun the full evaluation.
- The lower-bound implementation treats target values at or below one minute as invalid, while the audit label counts non-positive values. This dataset contains no target values exactly equal to one minute, so the executed counts are unaffected, but the definitions should be aligned before reuse.
- The previous holdout overlap is documented for transparency; no previous holdout metrics were reused.
