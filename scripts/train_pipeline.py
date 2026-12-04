"""Reproducible cleaning, chronological evaluation, diagnostics and model training."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/dirty_logistics_250k.csv"
PROCESSED, FIGURES, TABLES, MODELS = [ROOT / p for p in ("data/processed", "outputs/figures", "outputs/tables", "models")]
for folder in (PROCESSED, FIGURES, TABLES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "delivery_time_minutes"
PROMISED = "promised_delivery_minutes"
RAW_NUMERIC = ["dispatch_hour", "dispatch_minute", "distance_km", "package_weight_kg", "planned_stops_before_delivery", "driver_workload", "driver_experience_months", "driver_prior_avg_delivery_minutes", PROMISED]
ENGINEERED_NUMERIC = RAW_NUMERIC + ["dispatch_year", "dispatch_month", "dispatch_dayofweek", "dispatch_is_weekend", "dispatch_hour_sin", "dispatch_hour_cos"]
CATEGORICAL = ["emirate", "delivery_zone", "hub_code", "traffic_level", "weather_condition", "vehicle_type", "service_type", "package_category", "package_size", "payment_method", "road_type", "address_quality", "building_access"]
BUSINESS_NAMES = {"dispatch_hour": "Dispatch hour", "dispatch_minute": "Dispatch minute", "distance_km": "Route distance (km)", "package_weight_kg": "Package weight (kg)", "planned_stops_before_delivery": "Planned stops before delivery", "driver_workload": "Driver workload", "driver_experience_months": "Driver experience (months)", "driver_prior_avg_delivery_minutes": "Driver prior average (minutes)", PROMISED: "Promised delivery (minutes)", "dispatch_year": "Dispatch year", "dispatch_month": "Dispatch month", "dispatch_dayofweek": "Dispatch day of week", "dispatch_is_weekend": "Weekend dispatch", "dispatch_hour_sin": "Dispatch hour sine", "dispatch_hour_cos": "Dispatch hour cosine"}


def numeric_clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype("string").str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    audit: dict = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1]), "raw_missing_cells": int(df.isna().sum().sum())}
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    audit["exact_duplicates_removed"] = before - len(df)
    for col in ["distance_km", "package_weight_kg", "driver_experience_months", TARGET]:
        df[col] = numeric_clean(df[col])
    for col in ["dispatch_hour", "dispatch_minute", "planned_stops_before_delivery", "driver_workload", "driver_prior_avg_delivery_minutes", PROMISED]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    mappings = {
        "emirate": {"abu dhabi": "Abu Dhabi", "dubai": "Dubai", "sharjah": "Sharjah", "ajman": "Ajman", "ras al khaimah": "Ras Al Khaimah", "fujairah": "Fujairah", "umm al quwain": "Umm Al Quwain"},
        "traffic_level": {"heavy": "Heavy", "moderate": "Moderate", "light": "Light"},
        "vehicle_type": {"motor cycle": "Motorcycle", "motorcycle": "Motorcycle", "car": "Car", "van": "Van", "electric van": "Electric Van"},
        "service_type": {"standard": "Standard", "express": "Express", "same day": "Same Day"},
        "package_category": {x.lower(): x for x in ["Electronics", "Documents", "Food", "Grocery", "Clothing", "Household"]},
    }
    for col, mapping in mappings.items():
        df[col] = df[col].astype("string").str.strip().str.lower().map(mapping)
    for col in [c for c in CATEGORICAL if c not in mappings]:
        df[col] = df[col].astype("string").str.strip()
    df["dispatch_datetime"] = pd.to_datetime(df["dispatch_date"], format="mixed", dayfirst=True, errors="coerce")
    invalid_date = df["dispatch_datetime"].isna() | (df["dispatch_datetime"] > pd.Timestamp("2026-09-30"))
    audit["invalid_or_future_dates"] = int(invalid_date.sum())
    df.loc[invalid_date, "dispatch_datetime"] = pd.NaT
    date_values = df["dispatch_datetime"].dropna().sort_values()
    df["dispatch_datetime"] = df["dispatch_datetime"].fillna(date_values.iloc[len(date_values) // 2])
    df["dispatch_hour"] = df["dispatch_hour"].where(df["dispatch_hour"].between(0, 23))
    df["dispatch_minute"] = df["dispatch_minute"].where(df["dispatch_minute"].between(0, 59))
    audit["target_missing_or_unparseable"] = int(df[TARGET].isna().sum())
    audit["target_nonpositive_removed"] = int((df[TARGET] <= 0).sum())
    audit["target_impossible_over_720_removed"] = int((df[TARGET] > 720).sum())
    for col, low in [("distance_km", 0.1), ("package_weight_kg", 0.01), ("driver_experience_months", 0), (TARGET, 1)]:
        df[col] = df[col].where(df[col] > low)
    audit["target_genuine_long_deliveries_retained_180_to_720"] = int(df[TARGET].between(180, 720, inclusive="both").sum())
    df = df[df[TARGET].between(1, 720, inclusive="both")].copy()
    for col in ["distance_km", "package_weight_kg", "driver_experience_months", "dispatch_hour", "dispatch_minute", "driver_prior_avg_delivery_minutes"]:
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Unknown")
    df["dispatch_year"] = df["dispatch_datetime"].dt.year
    df["dispatch_month"] = df["dispatch_datetime"].dt.month
    df["dispatch_dayofweek"] = df["dispatch_datetime"].dt.day_of_week
    df["dispatch_is_weekend"] = (df["dispatch_dayofweek"] >= 5).astype(int)
    df["dispatch_hour_sin"] = np.sin(2 * np.pi * df["dispatch_hour"] / 24)
    df["dispatch_hour_cos"] = np.cos(2 * np.pi * df["dispatch_hour"] / 24)
    df = df.sort_values("dispatch_datetime").reset_index(drop=True)
    audit.update({"clean_rows": int(len(df)), "clean_missing_cells": int(df.isna().sum().sum()), "target_min": float(df[TARGET].min()), "target_max": float(df[TARGET].max())})
    return df, audit


def metrics(y_true, prediction) -> dict:
    mse = mean_squared_error(y_true, prediction)
    return {"MAE": mean_absolute_error(y_true, prediction), "MSE": mse, "RMSE": mse ** 0.5, "R2": r2_score(y_true, prediction)}


def make_pipeline(estimator, numeric_features=ENGINEERED_NUMERIC, categorical_features=CATEGORICAL):
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))])
    preprocess = ColumnTransformer([("num", numeric_pipe, numeric_features), ("cat", categorical_pipe, categorical_features)])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def save_diagnostic_figures(y_true, prediction, dates, groups):
    residual = y_true.to_numpy() - prediction
    diag = pd.DataFrame({"actual": y_true.to_numpy(), "predicted": prediction, "residual": residual, "absolute_error": np.abs(residual), "dispatch_datetime": dates.to_numpy()})
    plt.figure(figsize=(8, 6)); sns.scatterplot(data=diag.sample(min(12000, len(diag)), random_state=42), x="actual", y="predicted", alpha=.3, color="#0D9488"); lim=[diag.actual.min(), diag.actual.max()]; plt.plot(lim, lim, "--", color="#243B53"); plt.xlabel("Actual delivery time (minutes)"); plt.ylabel("Predicted delivery time (minutes)"); plt.title("Actual versus predicted delivery time"); plt.tight_layout(); plt.savefig(FIGURES / "actual_vs_predicted.png", dpi=160); plt.close()
    plt.figure(figsize=(9, 5)); sns.histplot(diag.residual, bins=60, kde=True, color="#0D9488"); plt.axvline(0, color="#243B53", linestyle="--"); plt.xlabel("Residual: actual − predicted (minutes)"); plt.title("Residual distribution"); plt.tight_layout(); plt.savefig(FIGURES / "residual_distribution.png", dpi=160); plt.close()
    plt.figure(figsize=(9, 5)); sns.scatterplot(data=diag.sample(min(12000, len(diag)), random_state=42), x="predicted", y="residual", alpha=.3, color="#64748B"); plt.axhline(0, color="#243B53", linestyle="--"); plt.xlabel("Predicted delivery time (minutes)"); plt.ylabel("Residual (minutes)"); plt.title("Residuals versus predictions"); plt.tight_layout(); plt.savefig(FIGURES / "residuals_vs_predicted.png", dpi=160); plt.close()
    diag.to_csv(TABLES / "test_predictions.csv", index=False)
    rows = []
    for name, values in groups.items():
        group_df = pd.DataFrame({"group": values.to_numpy(), "actual": y_true.to_numpy(), "predicted": prediction})
        for key, part in group_df.groupby("group", dropna=False):
            rows.append({"Group": name, "Segment": key, "Count": len(part), **metrics(part.actual, part.predicted)})
    pd.DataFrame(rows).to_csv(TABLES / "subgroup_error_analysis.csv", index=False)


def main() -> None:
    raw = pd.read_csv(RAW, low_memory=False)
    raw.head(1000).to_csv(PROCESSED / "raw_sample_1000.csv", index=False)
    cleaned, audit = clean_data(raw)
    cleaned.to_csv(PROCESSED / "clean_logistics.csv", index=False)
    (TABLES / "cleaning_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    pd.DataFrame({"column": raw.columns, "dtype_raw": raw.dtypes.astype(str).values, "missing_raw": raw.isna().sum().values, "n_unique_raw": raw.nunique(dropna=True).values}).to_csv(TABLES / "data_profile.csv", index=False)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5)); sns.histplot(cleaned[TARGET], bins=60, kde=True, color="#0D9488"); plt.title("Delivery time distribution after cleaning"); plt.xlabel("Minutes"); plt.tight_layout(); plt.savefig(FIGURES / "target_distribution.png", dpi=160); plt.close()
    plt.figure(figsize=(10, 5)); sns.boxplot(data=cleaned, x="traffic_level", y=TARGET, order=["Light", "Moderate", "Heavy"], color="#99F6E4"); plt.title("Delivery time by traffic level"); plt.tight_layout(); plt.savefig(FIGURES / "traffic_boxplot.png", dpi=160); plt.close()
    plt.figure(figsize=(10, 5)); sns.scatterplot(data=cleaned.sample(min(12000, len(cleaned)), random_state=42), x="distance_km", y=TARGET, hue="service_type", alpha=.35, palette=["#0D9488", "#243B53", "#64748B"]); plt.title("Distance and delivery time"); plt.tight_layout(); plt.savefig(FIGURES / "distance_scatter.png", dpi=160); plt.close()
    corr = cleaned[ENGINEERED_NUMERIC + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(10)
    corr.rename("correlation").to_csv(TABLES / "top_numeric_correlations.csv")
    plt.figure(figsize=(8, 5)); corr.sort_values().plot(kind="barh", color="#0D9488"); plt.title("Top numeric relationships with delivery time"); plt.xlabel("Pearson correlation"); plt.tight_layout(); plt.savefig(FIGURES / "correlations.png", dpi=160); plt.close()

    feature_cols = ENGINEERED_NUMERIC + CATEGORICAL
    X, y = cleaned[feature_cols], cleaned[TARGET]
    n = len(cleaned); train_end, validation_end = int(n * .64), int(n * .80)
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:validation_end], y.iloc[train_end:validation_end]
    X_test, y_test = X.iloc[validation_end:], y.iloc[validation_end:]
    base = {"Dummy Regressor": DummyRegressor(strategy="median"), "Linear Regression": LinearRegression(), "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=18, min_samples_leaf=5), "Random Forest": RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1, max_features="sqrt", min_samples_leaf=2), "Extra Trees": ExtraTreesRegressor(n_estimators=80, random_state=42, n_jobs=-1, max_features="sqrt", min_samples_leaf=2)}
    validation_rows, candidates = [], {}
    for name, estimator in base.items():
        pipe = make_pipeline(estimator); pipe.fit(X_train, y_train); pred = pipe.predict(X_val)
        validation_rows.append({"Model": name, "Selection set": "Validation (16%)", **metrics(y_val, pred)}); candidates[name] = pipe
    tune_n = min(60000, len(X_train)); tune_X, tune_y = X_train.iloc[:tune_n], y_train.iloc[:tune_n]
    grids = {"Tuned Decision Tree": (DecisionTreeRegressor(random_state=42), {"model__max_depth": [12, 18, 24], "model__min_samples_leaf": [2, 5]}), "Tuned Random Forest": (RandomForestRegressor(random_state=42, n_jobs=-1), {"model__n_estimators": [60], "model__max_depth": [16, None], "model__min_samples_leaf": [1, 3]}), "Tuned Extra Trees": (ExtraTreesRegressor(random_state=42, n_jobs=-1), {"model__n_estimators": [60], "model__max_depth": [16, None], "model__min_samples_leaf": [1, 3]})}
    tuning_rows = []
    for name, (estimator, grid) in grids.items():
        search = GridSearchCV(make_pipeline(estimator), grid, scoring="neg_root_mean_squared_error", cv=TimeSeriesSplit(n_splits=3), n_jobs=-1, refit=True, return_train_score=False)
        search.fit(tune_X, tune_y); pipe = search.best_estimator_; pred = pipe.predict(X_val)
        validation_rows.append({"Model": name, "Selection set": "Validation (16%)", **metrics(y_val, pred)}); candidates[name] = pipe
        tuning_rows.append({"Model": name, "Best parameters": json.dumps(search.best_params_, default=str), "Best CV RMSE": -search.best_score_})
    validation_df = pd.DataFrame(validation_rows).sort_values("RMSE")
    validation_df.to_csv(TABLES / "model_validation.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(TABLES / "hyperparameter_tuning.csv", index=False)
    best_name = validation_df.iloc[0]["Model"]
    final_rows, refit_candidates = [], {}
    X_fit, y_fit = X.iloc[:validation_end], y.iloc[:validation_end]
    for name, pipe in candidates.items():
        pipe.fit(X_fit, y_fit); pred = pipe.predict(X_test); refit_candidates[name] = pipe
        final_rows.append({"Model": name, "Evaluation set": "Final chronological test (20%)", **metrics(y_test, pred)})
    final_df = pd.DataFrame(final_rows).sort_values("RMSE")
    final_df.to_csv(TABLES / "model_evaluation.csv", index=False)
    best_model = refit_candidates[best_name]; test_pred = best_model.predict(X_test)
    joblib.dump(best_model, MODELS / "delivery_time_model.joblib")
    no_promised_nums = [c for c in ENGINEERED_NUMERIC if c != PROMISED]
    no_promised_model = make_pipeline(clone(best_model.named_steps["model"]), no_promised_nums, CATEGORICAL)
    no_promised_model.fit(X_fit[no_promised_nums + CATEGORICAL], y_fit)
    no_promised_pred = no_promised_model.predict(X_test[no_promised_nums + CATEGORICAL])
    pd.DataFrame([{ "Model": "Promised delivery duration baseline", "Feature configuration": "Direct promised duration", "Evaluation set": "Final chronological test (20%)", **metrics(y_test, X_test[PROMISED].to_numpy())}, {"Model": best_name, "Feature configuration": "Promised feature included", "Evaluation set": "Final chronological test (20%)", **metrics(y_test, test_pred)}, {"Model": best_name, "Feature configuration": "Promised feature excluded", "Evaluation set": "Final chronological test (20%)", **metrics(y_test, no_promised_pred)}]).to_csv(TABLES / "promised_delivery_comparison.csv", index=False)
    ablation_rows = []
    for label, nums in [("Before feature engineering", RAW_NUMERIC), ("After feature engineering", ENGINEERED_NUMERIC)]:
        for model_name, estimator in [("Linear Regression", LinearRegression()), ("Random Forest", RandomForestRegressor(n_estimators=60, random_state=42, n_jobs=-1, max_features="sqrt", min_samples_leaf=2))]:
            pipe = make_pipeline(estimator, nums, CATEGORICAL); pipe.fit(X_train[nums + CATEGORICAL], y_train); pred = pipe.predict(X_val[nums + CATEGORICAL]); ablation_rows.append({"Feature set": label, "Model": model_name, "Selection set": "Validation (16%)", **metrics(y_val, pred)})
    pd.DataFrame(ablation_rows).to_csv(TABLES / "feature_engineering_ablation.csv", index=False)
    perm_sample = X_test.sample(min(5000, len(X_test)), random_state=42); perm_y = y_test.loc[perm_sample.index]
    perm = permutation_importance(best_model, perm_sample, perm_y, scoring="neg_mean_absolute_error", n_repeats=5, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame({"Feature": [BUSINESS_NAMES.get(c, c.replace("_", " ").title()) for c in feature_cols], "Importance (MAE increase)": perm.importances_mean, "Std": perm.importances_std}).sort_values("Importance (MAE increase)", ascending=False)
    perm_df.to_csv(TABLES / "permutation_feature_importance.csv", index=False)
    perm_top = perm_df.head(20).sort_values("Importance (MAE increase)")
    plt.figure(figsize=(9, 6)); plt.barh(perm_top["Feature"], perm_top["Importance (MAE increase)"], color="#0D9488"); plt.xlabel("Increase in MAE when feature is shuffled"); plt.title("Permutation feature importance — final test sample"); plt.tight_layout(); plt.savefig(FIGURES / "feature_importance.png", dpi=160); plt.close()
    groups = {"Traffic": cleaned.loc[X_test.index, "traffic_level"], "Emirate": cleaned.loc[X_test.index, "emirate"], "Service type": cleaned.loc[X_test.index, "service_type"], "Distance band": pd.cut(cleaned.loc[X_test.index, "distance_km"], bins=[0, 5, 15, 100], labels=["Short (≤5 km)", "Medium (5–15 km)", "Long (>15 km)"])}
    save_diagnostic_figures(y_test, test_pred, cleaned.loc[X_test.index, "dispatch_datetime"], groups)
    metadata = {"model_name": best_name, "feature_columns": feature_cols, "numeric_features": ENGINEERED_NUMERIC, "categorical_features": CATEGORICAL, "best_params": tuning_rows, "split": {"train": "64%", "validation": "16%", "test": "20%", "selection_rule": "lowest validation RMSE", "test_reserved_until_selection": True}, "target": TARGET, "promised_feature_included": True, "outlier_policy": "Remove non-positive targets and >720-minute impossible injected extremes; retain positive 180–720 minute long deliveries.", "validation_best": validation_df.iloc[0].to_dict(), "test_metrics_selected_model": metrics(y_test, test_pred)}
    (MODELS / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    print(json.dumps({"audit": audit, "selected_by_validation": best_name, "validation": validation_df.to_dict(orient="records"), "test": final_df.to_dict(orient="records")}, indent=2, default=float))


if __name__ == "__main__":
    main()
