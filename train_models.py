"""Train and export JobLens salary prediction models + real benchmark metadata.

Usage:
    python train_models.py --data path/to/job_salary_prediction_dataset.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

CAT_COLS = [
    "job_title",
    "education_level",
    "industry",
    "company_size",
    "location",
    "remote_work",
]
NUM_COLS = ["experience_years", "skills_count", "certifications"]
FEATURE_COLS = CAT_COLS + NUM_COLS
TARGET_COL = "salary"

DEFAULT_DATA_PATH = (
    r"C:\Users\Reshma\.gemini\antigravity\scratch\joblens_large\job_salary_prediction_dataset.csv"
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None))) * 100)
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mape": round(mape, 2),
    }


def group_stats(df: pd.DataFrame, col: str) -> list[dict]:
    grouped = (
        df.groupby(col)[TARGET_COL]
        .agg(
            count="count",
            min="min",
            p25=lambda s: s.quantile(0.25),
            median="median",
            mean="mean",
            p75=lambda s: s.quantile(0.75),
            max="max",
        )
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    records = []
    for _, row in grouped.iterrows():
        records.append(
            {
                "label": str(row[col]),
                "count": int(row["count"]),
                "min": round(float(row["min"]), 0),
                "p25": round(float(row["p25"]), 0),
                "median": round(float(row["median"]), 0),
                "mean": round(float(row["mean"]), 0),
                "p75": round(float(row["p75"]), 0),
                "max": round(float(row["max"]), 0),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Train JobLens ML models")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to CSV dataset")
    parser.add_argument("--out-dir", default="models", help="Directory to save model artifacts")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from: {args.data}")
    df = pd.read_csv(args.data)
    df = df[FEATURE_COLS + [TARGET_COL]].dropna().reset_index(drop=True)
    print(f"Loaded {len(df):,} clean rows x {df.shape[1]} columns")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1. Linear Regression Pipeline
    print("Training LinearRegression pipeline...")
    lr_pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    lr_pipe = Pipeline([("pre", lr_pre), ("model", LinearRegression())])
    lr_pipe.fit(X_train, y_train)
    lr_pred = lr_pipe.predict(X_test)
    lr_metrics = compute_metrics(y_test, lr_pred)
    print(f"  LR  -> {lr_metrics}")

    # 2. HistGradientBoostingRegressor Pipeline with native categorical support
    print("Training HistGradientBoostingRegressor pipeline...")
    hgb_pre = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    cat_indices = list(range(len(CAT_COLS)))
    hgb_pipe = Pipeline(
        [
            ("pre", hgb_pre),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.08,
                    max_depth=8,
                    categorical_features=cat_indices,
                    random_state=42,
                ),
            ),
        ]
    )
    hgb_pipe.fit(X_train, y_train)
    hgb_pred = hgb_pipe.predict(X_test)
    hgb_metrics = compute_metrics(y_test, hgb_pred)
    print(f"  HGB -> {hgb_metrics}")

    # 3. Permutation importance on a 5,000-row sample of the held-out test set
    print("Computing permutation feature importance...")
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
    perm = permutation_importance(
        hgb_pipe,
        X_test.iloc[sample_idx],
        y_test[sample_idx],
        n_repeats=5,
        random_state=42,
        scoring="r2",
    )
    raw_imp = np.maximum(perm.importances_mean, 0.0)
    total_imp = float(raw_imp.sum()) or 1.0
    feature_importance = sorted(
        [
            {
                "feature": col,
                "importance_r2": round(float(val), 4),
                "importance_pct": round(float(val / total_imp * 100), 2),
            }
            for col, val in zip(FEATURE_COLS, perm.importances_mean)
        ],
        key=lambda r: r["importance_r2"],
        reverse=True,
    )
    for row in feature_importance:
        print(f"  {row['feature']:18s}: {row['importance_pct']:5.2f}% (dR2={row['importance_r2']:.4f})")

    # 4. Sample of actual vs predicted points for charts
    scatter_idx = rng.choice(len(y_test), size=min(400, len(y_test)), replace=False)
    actual_vs_pred = [
        {
            "actual": round(float(y_test[i]), 0),
            "hgb_pred": round(float(hgb_pred[i]), 0),
            "lr_pred": round(float(lr_pred[i]), 0),
            "role": str(X_test.iloc[i]["job_title"]),
            "location": str(X_test.iloc[i]["location"]),
        }
        for i in scatter_idx
    ]

    # 5. Residual summary for calibrated prediction intervals
    residuals = y_test - hgb_pred
    p10_err, p90_err = np.percentile(residuals, [10, 90])

    # 6. Build metadata JSON
    categories = {c: sorted(df[c].astype(str).unique().tolist()) for c in CAT_COLS}
    numeric_ranges = {
        c: {
            "min": int(df[c].min()),
            "max": int(df[c].max()),
            "median": int(df[c].median()),
            "mean": round(float(df[c].mean()), 2),
        }
        for c in NUM_COLS
    }

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_source": "Kaggle - Job Salary Prediction Dataset (hosan707)",
        "rows_total": int(len(df)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "categories": categories,
        "numeric_ranges": numeric_ranges,
        "salary_stats": {
            "min": round(float(y.min()), 0),
            "p25": round(float(np.percentile(y, 25)), 0),
            "median": round(float(np.median(y)), 0),
            "mean": round(float(np.mean(y)), 0),
            "p75": round(float(np.percentile(y, 75)), 0),
            "max": round(float(y.max()), 0),
            "std": round(float(np.std(y)), 0),
        },
        "models": {
            "hist_gradient_boosting": {
                "name": "HistGradientBoostingRegressor",
                **hgb_metrics,
                "p10_residual": round(float(p10_err), 2),
                "p90_residual": round(float(p90_err), 2),
                "is_best": True,
            },
            "linear_regression": {
                "name": "LinearRegression (One-Hot Encoding)",
                **lr_metrics,
                "is_best": False,
            },
        },
        "feature_importance": feature_importance,
        "benchmarks": {
            "by_job_title": group_stats(df, "job_title"),
            "by_location": group_stats(df, "location"),
            "by_education": group_stats(df, "education_level"),
            "by_company_size": group_stats(df, "company_size"),
            "by_remote_work": group_stats(df, "remote_work"),
            "by_industry": group_stats(df, "industry"),
            "by_experience": group_stats(df, "experience_years"),
        },
        "actual_vs_pred_sample": actual_vs_pred,
    }

    # 7. Save artifacts
    lr_path = out_dir / "model_lr.joblib"
    hgb_path = out_dir / "model_hgb.joblib"
    meta_path = out_dir / "model_metadata.json"

    joblib.dump(lr_pipe, lr_path, compress=3)
    joblib.dump(hgb_pipe, hgb_path, compress=3)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved artifacts to {out_dir.resolve()}:")
    print(f"  {lr_path.name:22s} ({lr_path.stat().st_size / 1024:,.1f} KB)")
    print(f"  {hgb_path.name:22s} ({hgb_path.stat().st_size / 1024:,.1f} KB)")
    print(f"  {meta_path.name:22s} ({meta_path.stat().st_size / 1024:,.1f} KB)")


if __name__ == "__main__":
    main()
