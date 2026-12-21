
import argparse
import json
from pathlib import Path

import pandas as pd
from pandas.api.types import (
    is_numeric_dtype,
    is_datetime64_any_dtype,
    is_bool_dtype
)


def load_dataset(file_path, sheet_name=None):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    extension = path.suffix.lower()

    if extension == ".csv":
        return pd.read_csv(path)

    if extension in [".xlsx", ".xlsm"]:
        if sheet_name:
            return pd.read_excel(path, sheet_name=sheet_name)

        sheets = pd.read_excel(path, sheet_name=None)

        if not sheets:
            raise ValueError("No sheets found.")

        column_sets = [list(sheet.columns) for sheet in sheets.values()]

        if not all(columns == column_sets[0] for columns in column_sets):
            raise ValueError(
                "Excel sheets have different columns. "
                "Please select a sheet."
            )

        return pd.concat(sheets.values(), ignore_index=True)

    raise ValueError("Supported formats: CSV, XLSX and XLSM.")


def profile_column(series):
    total = len(series)
    missing = int(series.isna().sum())
    valid = total - missing
    unique = int(series.nunique())

    result = {
        "data_type": str(series.dtype),
        "total_values": total,
        "missing_values": missing,
        "missing_percentage": round(
            missing / total * 100, 4
        ) if total else 0,
        "unique_values": unique,
        "unique_percentage": round(
            unique / valid * 100, 4
        ) if valid else 0,
        "is_constant": unique == 1 and valid > 0,
        "is_entirely_missing": valid == 0
    }

    values = series.dropna()

    if is_numeric_dtype(series):
        if not values.empty:
            result["statistics"] = {
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "standard_deviation": float(values.std())
                if len(values) > 1 else 0,
                "percentiles": {
                    str(p): float(values.quantile(p))
                    for p in [0.01, 0.25, 0.50, 0.75, 0.95, 0.99]
                }
            }

    elif is_datetime64_any_dtype(series):
        if not values.empty:
            result["date_range"] = {
                "earliest": str(values.min()),
                "latest": str(values.max())
            }

    elif is_bool_dtype(series):
        result["value_distribution"] = {
            str(key): int(count)
            for key, count in values.value_counts().head(5).items()
        }

    else:
        if not values.empty:
            result["top_values"] = [
                {
                    "value": str(value),
                    "count": int(count)
                }
                for value, count in values.value_counts().head(5).items()
            ]

            result["average_text_length"] = round(
                values.astype(str).str.len().mean(), 2
            )

    return result


def profile_dataset(df):
    if df.empty:
        raise ValueError("The dataset is empty.")

    if len(df.columns) == 0:
        raise ValueError("The dataset has no columns.")

    columns = {
        str(column): profile_column(df[column])
        for column in df.columns
    }

    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    report = {
        "dataset_summary": {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "total_cells": int(df.size),
            "duplicate_rows": duplicate_count,
            "duplicate_percentage": round(
                duplicate_count / len(df) * 100, 4
            ),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum() / (1024 ** 2), 2
            ),
            "total_missing_values": missing_count,
            "overall_missing_percentage": round(
                missing_count / df.size * 100, 4
            )
        },
        "columns": columns
    }

    return report


def main():
    parser = argparse.ArgumentParser(
        description="DataGuard Generic Data Profiler"
    )

    parser.add_argument("file", help="CSV or Excel file path")
    parser.add_argument("--sheet", default=None)

    args = parser.parse_args()

    print("\nLoading dataset...")

    df = load_dataset(args.file, args.sheet)

    print("Dataset loaded successfully.")
    print("Shape:", df.shape)

    print("\nGenerating profile...")

    report = profile_dataset(df)

    output_path = Path("data_profile.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print("\n========== DATASET SUMMARY ==========")
    print(json.dumps(report["dataset_summary"], indent=4))

    print("\n========== COLUMN PROFILES ==========")

    for name, details in report["columns"].items():
        print(f"\n{name}")
        print(json.dumps(details, indent=4))

    print("\nProfile saved:", output_path)


if __name__ == "__main__":
    main()
