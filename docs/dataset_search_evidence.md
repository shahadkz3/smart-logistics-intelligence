# Dataset selection and search evidence

The official CDS4003 brief requires evidence of dataset search and permits synthetic data only when no suitable real dataset is found with written approval. The supplied dataset is therefore treated transparently as synthetic and the instructor approval requirement remains a milestone item; this repository does not claim approval that was not provided.

| Source checked | Search focus | Decision |
|---|---|---|
| Kaggle datasets | last-mile delivery time, logistics regression | Candidate sources can vary in licence and often do not meet the 200k/20-column threshold; not used here. |
| UCI Machine Learning Repository | delivery/logistics regression | No verified candidate was used for this project. |
| Google Dataset Search | delivery duration and courier operations | No source is claimed as selected without preserving source/licence evidence. |
| Supplied course artifact | `dirty_logistics_250k.csv` plus generator | Used because it meets 250k rows/25 columns and intentionally contains auditable quality defects. |

The generator explicitly records the defects in `data/raw/injected_quality_issues.csv` when regenerated. Because synthetic use needs instructor approval under the brief, the student should attach the written approval or replace this dataset before submission if required by the instructor.
