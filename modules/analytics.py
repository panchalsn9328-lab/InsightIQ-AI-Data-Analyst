"""Reusable analytics functions for InsightIQ."""
import numpy as np
import pandas as pd
from scipy import stats


def generate_data_profile(df):
    """Return dataset-level and per-column quality information."""
    profile = {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": float(round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2)),
        "columns": [],
    }
    for column in df.columns:
        series = df[column]
        profile["columns"].append({
            "name": str(column),
            "data_type": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_percentage": float(round(series.isna().mean() * 100, 2)),
            "unique_values": int(series.nunique(dropna=True)),
        })
    return profile


def generate_statistical_summary(df):
    """Calculate descriptive statistics for numerical columns."""
    numeric_df = df.select_dtypes(include="number")
    return {} if numeric_df.empty else numeric_df.describe().round(2).to_dict()


def detect_outliers(df):
    """Detect numerical outliers using the IQR method."""
    results = {}
    for column in df.select_dtypes(include="number").columns:
        series = df[column].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        results[str(column)] = {
            "outlier_count": int(((series < lower) | (series > upper)).sum()),
            "lower_limit": float(round(lower, 2)),
            "upper_limit": float(round(upper, 2)),
        }
    return results


def generate_correlation_matrix(df):
    """Calculate correlations between numerical columns."""
    numeric_df = df.select_dtypes(include="number")
    return None if numeric_df.shape[1] < 2 else numeric_df.corr().round(3)


def calculate_column_statistics(df, column):
    """Calculate detailed statistics for one numerical column."""
    if column not in df.columns:
        raise ValueError("Column not found.")
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return None
    modes = series.mode()
    skewness = None
    if len(series) > 2 and series.nunique() > 1:
        value = stats.skew(series, nan_policy="omit")
        if np.isfinite(value):
            skewness = round(float(value), 3)
    return {
        "count": int(series.count()),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "mode": round(float(modes.iloc[0]), 2) if not modes.empty else None,
        "standard_deviation": round(float(series.std()), 2) if len(series) > 1 else 0.0,
        "minimum": round(float(series.min()), 2),
        "maximum": round(float(series.max()), 2),
        "skewness": skewness,
    }
