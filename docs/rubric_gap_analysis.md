# CDS4003 rubric gap analysis

This review is based on the official project brief summarized in `official_requirements_summary.md` and the executed project artifacts.

## Implemented technical evidence

- Seven-stage workflow: business framing, data assessment, cleaning, EDA, modelling, tuning and Streamlit deployment.
- 250,000 rows and 25 columns with a clear regression target.
- Missing values, exact duplicates, inconsistent labels/formats, invalid values and outliers are handled and audited.
- Dummy, Linear Regression, Decision Tree and Random Forest comparison with MAE, MSE, RMSE and R².
- Chronological 64/16/20 training-validation-testing split and training-only TimeSeriesSplit/GridSearchCV.
- Seven-page application with filters, charts, KPI cards, validation and actual-model prediction.
- README, requirements, data dictionary, generator, notebooks, outputs, model metadata and AI declaration.

## Submission items requiring student/instructor action

- Synthetic data requires written instructor approval under the brief. No approval is claimed in this repository.
- Dataset-search evidence should be supplemented with the student's actual search dates, screenshots/URLs, licence checks and rejected alternatives if required at milestone review.
- The individual written assessment and critical reflection must be written independently by the student; AI-generated prose must not be submitted.
- GitHub publication to the Shahad-owned repository is complete for this project. Streamlit Community Cloud publication and any instructor access arrangement remain student/team actions.

## Technical limitations requiring consideration

- The cleaning function performs selected median imputations before the chronological split. This creates a preprocessing leakage risk for a strict Mastering-level review; the saved model and metrics have not been changed. A clean submission revision should fit all imputers within training-only pipelines and rerun the evaluation.
- The saved model was recompressed with joblib compression and verified against the original test predictions; it is approximately 85 MB and below GitHub's 100 MB per-file limit. The raw CSV is approximately 38 MB and the cleaned CSV is approximately 52 MB, so all required local artifacts can be included in this repository.
- The five notebooks are primarily documentation shells; their code cells are not executed in the saved files. The executable evidence is in `scripts/` and `outputs/`, so notebook execution evidence should be completed if the rubric requires executed notebooks.
- The local folder now has a Git repository with a `main` branch and a project-scoped remote; commit history is available for review. This does not replace any required team commit-history evidence.
