"""Audit identity overlap between the prior 80/20 holdout and the revised 64/16/20 split."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/dirty_logistics_250k.csv"
CLEAN = ROOT / "data/processed/clean_logistics.csv"
OUTPUT = ROOT / "outputs/tables/split_overlap_analysis.json"


def main() -> None:
    clean = pd.read_csv(CLEAN, usecols=["delivery_id", "dispatch_datetime"], parse_dates=["dispatch_datetime"])
    raw = pd.read_csv(RAW, low_memory=False)
    raw = raw.drop_duplicates().copy()
    raw["target_numeric"] = pd.to_numeric(raw["delivery_time_minutes"], errors="coerce")
    raw["dispatch_datetime"] = pd.to_datetime(raw["dispatch_date"], format="mixed", dayfirst=True, errors="coerce")
    # The executed cleaning pipeline imputes invalid/future dates before the target
    # filter, so all 350 >720-minute rows belong to the prior cleaned universe.
    date_values = raw["dispatch_datetime"].dropna().sort_values()
    raw["dispatch_datetime"] = raw["dispatch_datetime"].fillna(date_values.iloc[len(date_values) // 2])
    excluded_extremes = raw.loc[raw["target_numeric"].gt(720), ["delivery_id", "dispatch_datetime"]].copy()

    if len(excluded_extremes) != 350:
        raise ValueError(f"Expected 350 excluded >720-minute records, found {len(excluded_extremes)}")
    old_universe = pd.concat([clean, excluded_extremes], ignore_index=True).drop_duplicates("delivery_id")
    old_universe = old_universe.sort_values("dispatch_datetime", kind="stable").reset_index(drop=True)
    if len(old_universe) != 246000:
        raise ValueError(f"Expected reconstructed previous clean universe of 246000 rows, found {len(old_universe)}")

    old_test_size = int(len(old_universe) * 0.20)
    new_test_size = int(len(clean) * 0.20)
    old_test = set(old_universe.iloc[-old_test_size:]["delivery_id"])
    new_test = set(clean.sort_values("dispatch_datetime", kind="stable").iloc[-new_test_size:]["delivery_id"])
    overlap = old_test & new_test
    result = {
        "previous_split": "Chronological 80% train / 20% holdout on the prior 246,000-row cleaned universe",
        "current_split": "Chronological 64% train / 16% validation / 20% final test on the current 245,650-row cleaned universe",
        "previous_holdout_rows": old_test_size,
        "current_test_rows": new_test_size,
        "excluded_extreme_rows_not_in_current_clean_data": len(excluded_extremes),
        "holdout_overlap_rows": len(overlap),
        "holdout_overlap_percent_of_previous_holdout": round(100 * len(overlap) / old_test_size, 4),
        "previous_holdout_rows_not_in_current_test": len(old_test - new_test),
        "current_test_rows_not_in_previous_holdout": len(new_test - old_test),
        "interpretation": "The previous holdout and current final test overlap in delivery IDs because both are chronological end-period slices, but the boundaries differ after the new cleaning rule removed >720-minute records and after the 64/16/20 split was introduced. No previous holdout result was reused for current model selection or final evaluation.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
