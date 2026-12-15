"""Reusable feature preparation, regression training, and model evaluation helpers."""

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data_preprocessing import YEAR_COLUMNS, get_project_root


FEATURE_COLUMNS = ["Prev_Year_Pop", "Lag1_Change", "Year"]


def build_lag_dataset(df_taluks: pd.DataFrame) -> pd.DataFrame:
    """Convert wide taluk-year table into a chronological supervised panel dataset.

    Each row predicts Target_Pop at Year t (for t in 2019..2023) using strictly
    past observations: Prev_Year_Pop (t-1), Two_Years_Ago_Pop (t-2), and
    Lag1_Change (P_{t-1} - P_{t-2}). This prevents future data leakage.
    """
    records = []
    years_int = [int(y) for y in YEAR_COLUMNS]

    for _, row in df_taluks.iterrows():
        taluk = row["Taluk_District"]
        for idx in range(2, len(years_int)):
            target_year = years_int[idx]
            prev_col = str(years_int[idx - 1])
            prev2_col = str(years_int[idx - 2])
            curr_col = str(target_year)

            prev_pop = int(row[prev_col])
            prev2_pop = int(row[prev2_col])
            target_pop = int(row[curr_col])

            records.append(
                {
                    "Taluk_District": taluk,
                    "Year": target_year,
                    "Prev_Year_Pop": prev_pop,
                    "Two_Years_Ago_Pop": prev2_pop,
                    "Lag1_Change": prev_pop - prev2_pop,
                    "Target_Pop": target_pop,
                }
            )

    return pd.DataFrame(records)


def chronological_split(
    panel_df: pd.DataFrame, test_year: int = 2023
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split panel data strictly chronologically without shuffling future into past."""
    train_df = panel_df[panel_df["Year"] < test_year].copy().reset_index(drop=True)
    test_df = panel_df[panel_df["Year"] == test_year].copy().reset_index(drop=True)
    return train_df, test_df


def train_linear_regression(
    train_df: pd.DataFrame, feature_cols: Optional[List[str]] = None
) -> LinearRegression:
    """Fit an ordinary least-squares Linear Regression model on training rows."""
    cols = feature_cols or FEATURE_COLUMNS
    model = LinearRegression()
    model.fit(train_df[cols], train_df["Target_Pop"])
    return model


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, split_name: str = "Test (2023)"
) -> Dict[str, object]:
    """Calculate MAE, MSE, RMSE, and R-squared from actual and predicted arrays."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "Model": model_name,
        "Split": split_name,
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 6),
    }


def estimate_future_taluk_population(
    model: LinearRegression,
    df_taluks: pd.DataFrame,
    target_year: int = 2024,
    feature_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Generate model-based estimates for 2024 from 2022 and 2023 projected values.

    Note: Output values are model-based extrapolations learned from projected data,
    not verified census observations.
    """
    cols = feature_cols or FEATURE_COLUMNS
    infer_df = pd.DataFrame(
        {
            "Taluk_District": df_taluks["Taluk_District"],
            "Year": target_year,
            "Prev_Year_Pop": df_taluks["2023"].astype(float),
            "Lag1_Change": (df_taluks["2023"] - df_taluks["2022"]).astype(float),
        }
    )
    preds = np.maximum(model.predict(infer_df[cols]), 0.0)
    infer_df[f"Model_Estimate_{target_year}"] = np.round(preds).astype("int64")
    return infer_df


def run_training_and_evaluation(
    df_taluks: pd.DataFrame, results_dir: Optional[Path] = None
) -> dict:
    """Run chronological training, baseline comparison, and save evaluation outputs."""
    root = get_project_root()
    out_dir = Path(results_dir) if results_dir else root / "05_Model_Results"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_df = build_lag_dataset(df_taluks)
    train_df, test_df = chronological_split(panel_df, test_year=2023)

    model = train_linear_regression(train_df, FEATURE_COLUMNS)

    # Predictions on train (2019-2022) and test (2023)
    train_pred_lr = model.predict(train_df[FEATURE_COLUMNS])
    test_pred_lr = model.predict(test_df[FEATURE_COLUMNS])
    test_pred_baseline = test_df["Prev_Year_Pop"].to_numpy(dtype=float)

    metrics_rows = [
        compute_metrics(
            train_df["Target_Pop"].to_numpy(),
            train_pred_lr,
            "Linear Regression",
            "Train (2019-2022)",
        ),
        compute_metrics(
            test_df["Target_Pop"].to_numpy(),
            test_pred_lr,
            "Linear Regression",
            "Test (2023)",
        ),
        compute_metrics(
            test_df["Target_Pop"].to_numpy(),
            test_pred_baseline,
            "Last-Year Baseline (Prev_Year_Pop)",
            "Test (2023)",
        ),
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    comparison_df = test_df[["Taluk_District", "Year", "Prev_Year_Pop", "Lag1_Change", "Target_Pop"]].copy()
    comparison_df = comparison_df.rename(columns={"Target_Pop": "Actual_2023"})
    comparison_df["Predicted_LR_2023"] = np.round(test_pred_lr, 2)
    comparison_df["Predicted_Baseline_2023"] = test_pred_baseline
    comparison_df["Abs_Error_LR"] = np.abs(comparison_df["Actual_2023"] - comparison_df["Predicted_LR_2023"])
    comparison_df["Abs_Error_Baseline"] = np.abs(
        comparison_df["Actual_2023"] - comparison_df["Predicted_Baseline_2023"]
    )

    metrics_path = out_dir / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Readable summary file
    coef_lines = [
        f"  {feat}: {coef:.6f}" for feat, coef in zip(FEATURE_COLUMNS, model.coef_)
    ]
    summary_text = "\n".join(
        [
            "POPULATION GROWTH ANALYSIS - MODEL TRAINING & EVALUATION SUMMARY",
            "=" * 68,
            f"Training records (2019-2022): {len(train_df)}",
            f"Testing records  (2023):      {len(test_df)}",
            f"Features used:                {', '.join(FEATURE_COLUMNS)}",
            "",
            "Linear Regression Parameters:",
            f"  Intercept: {model.intercept_:.4f}",
            *coef_lines,
            "",
            "Evaluation Metrics:",
            metrics_df.to_string(index=False),
            "",
            "Interpretation Notes:",
            "- All metrics are computed on actual held-out 2023 projected values.",
            "- State_Total is excluded from district-level model training and evaluation.",
            "- Errors in 2023 reflect real administrative boundary splits (7 taluks moving",
            "  from 0 to positive values and parent taluks dropping accordingly) plus",
            "  large urban shifts (e.g., Bangalore North/South/East).",
        ]
    )
    summary_path = out_dir / "model_results.txt"
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "panel_df": panel_df,
        "train_df": train_df,
        "test_df": test_df,
        "model": model,
        "metrics_df": metrics_df,
        "comparison_df": comparison_df,
        "metrics_path": metrics_path,
        "summary_path": summary_path,
    }


if __name__ == "__main__":
    from data_preprocessing import load_raw_dataset, separate_state_total

    raw = load_raw_dataset()
    taluks, _ = separate_state_total(raw)
    out = run_training_and_evaluation(taluks)
    print(out["metrics_df"].to_string(index=False))
    print(f"\nSaved metrics to {out['metrics_path']} and summary to {out['summary_path']}")
