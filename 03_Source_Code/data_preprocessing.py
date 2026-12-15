"""Reusable data loading, inspection, cleaning, and State_Total separation helpers."""

from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd


YEAR_COLUMNS = ["2017", "2018", "2019", "2020", "2021", "2022", "2023"]


def get_project_root() -> Path:
    """Resolve the Population_Growth_Analysis project root directory."""
    cwd = Path.cwd().resolve()
    if (cwd / "01_Dataset").exists():
        return cwd
    if (cwd.parent / "01_Dataset").exists():
        return cwd.parent
    return Path(__file__).resolve().parent.parent


def locate_raw_dataset(project_root: Optional[Path] = None) -> Path:
    """Return the path to the original raw CSV dataset without modifying it."""
    root = project_root or get_project_root()
    candidates = [
        root / "01_Dataset" / "raw_dataset.csv",
        root / "01_Dataset" / "Projected_Population_In_Numbers_b(1).csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Raw CSV dataset not found in 01_Dataset/. "
        "Place Projected_Population_In_Numbers_b(1).csv or raw_dataset.csv inside 01_Dataset/."
    )


def load_raw_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw projected population dataset from CSV."""
    path = Path(filepath) if filepath else locate_raw_dataset()
    return pd.read_csv(path)


def inspect_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Run data-quality checks: shape, dtypes, missing values, duplicates, and zeros."""
    year_cols = [col for col in df.columns if col != "Taluk_District"]
    cleaned_names = df["Taluk_District"].astype(str).str.strip().str.lower()
    zero_mask = (df[year_cols] == 0).any(axis=1)

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_names_exact": int(df["Taluk_District"].duplicated().sum()),
        "duplicate_names_case_insensitive": int(cleaned_names.duplicated().sum()),
        "rows_with_zeros_count": int(zero_mask.sum()),
        "rows_with_zeros": df.loc[zero_mask, ["Taluk_District"] + year_cols].copy(),
    }


def separate_state_total(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the DataFrame into taluk/district rows and the State_Total aggregate row."""
    df_clean = df.copy()
    df_clean.columns = [str(col).strip() for col in df_clean.columns]
    df_clean["Taluk_District"] = df_clean["Taluk_District"].astype(str).str.strip()

    for col in YEAR_COLUMNS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="raise").astype("int64")

    is_state_total = df_clean["Taluk_District"].str.lower() == "state_total"
    df_state_total = df_clean.loc[is_state_total].reset_index(drop=True)
    df_taluks = df_clean.loc[~is_state_total].reset_index(drop=True)

    return df_taluks, df_state_total


def verify_state_total_reconciliation(
    df_taluks: pd.DataFrame, df_state_total: pd.DataFrame
) -> pd.DataFrame:
    """Compare the sum of taluk/district populations against the State_Total row."""
    taluk_sums = df_taluks[YEAR_COLUMNS].sum()
    state_vals = df_state_total[YEAR_COLUMNS].iloc[0]
    return pd.DataFrame(
        {
            "Taluk_Sum": taluk_sums,
            "State_Total": state_vals,
            "Difference": state_vals - taluk_sums,
        }
    )


def save_cleaned_dataset(
    df_taluks: pd.DataFrame, output_path: Optional[Path] = None
) -> Path:
    """Save the cleaned taluk/district dataset (excluding State_Total) to CSV."""
    root = get_project_root()
    target = Path(output_path) if output_path else root / "01_Dataset" / "cleaned_dataset.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    df_taluks.to_csv(target, index=False)
    return target


if __name__ == "__main__":
    raw_df = load_raw_dataset()
    taluks_df, state_df = separate_state_total(raw_df)
    saved_path = save_cleaned_dataset(taluks_df)
    print(f"Saved cleaned dataset ({taluks_df.shape[0]} rows, {taluks_df.shape[1]} cols) to {saved_path}")
