from typing import Any, Dict, List
import numpy as np
import pandas as pd

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


def compute_correlation_matrix(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return {"matrix": {}, "strong_pairs": []}

    corr = numeric_df.corr(method="pearson")
    matrix = {
        col: {c: round(float(v), 3) for c, v in row.items()}
        for col, row in corr.to_dict().items()
    }

    # Collect pairs where |r| is above the threshold (excludes self-correlation)
    strong_pairs: List[Dict[str, Any]] = []
    cols = corr.columns.tolist()
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1:]:
            r = corr.loc[col_a, col_b]
            if abs(r) >= settings.CORRELATION_THRESHOLD and not np.isnan(r):
                strong_pairs.append({
                    "col_a": col_a,
                    "col_b": col_b,
                    "correlation": round(float(r), 3),
                })

    strong_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return {"matrix": matrix, "strong_pairs": strong_pairs}


def detect_outliers(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """IQR method: flag values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR."""
    numeric_df = df.select_dtypes(include="number")
    outlier_report = []

    for col in numeric_df.columns:
        s = numeric_df[col].dropna()
        if len(s) < 4:
            continue

        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        mask = (s < lower) | (s > upper)
        n = int(mask.sum())
        if n > 0:
            outlier_report.append({
                "column": col,
                "outlier_count": n,
                "outlier_percentage": round(n / len(s) * 100, 2),
                "lower_bound": round(float(lower), 4),
                "upper_bound": round(float(upper), 4),
                "sample_outliers": s[mask].head(5).tolist(),
            })

    return outlier_report


def get_trend_summary(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Fit a linear slope over row index to get a rough trend direction per column."""
    numeric_df = df.select_dtypes(include="number")
    trends = []

    for col in numeric_df.columns:
        s = numeric_df[col].dropna()
        if len(s) < 3:
            continue
        try:
            slope, _ = np.polyfit(range(len(s)), s.values, 1)
            direction = "increasing" if slope > 0.01 else ("decreasing" if slope < -0.01 else "flat")
            trends.append({"column": col, "slope": round(float(slope), 6), "direction": direction})
        except Exception as e:
            logger.warning(f"Trend analysis failed for '{col}': {e}")

    return trends


def build_analysis_summary_text(
    df_info: Dict[str, Any],
    stats: List[Dict[str, Any]],
    correlations: Dict[str, Any],
    outliers: List[Dict[str, Any]],
    trends: List[Dict[str, Any]],
) -> str:
    """Build a short plain-text summary to feed into the LLM prompt."""
    lines = [
        f"Dataset: {df_info['rows']} rows, {df_info['columns']} columns.",
        f"Numeric columns: {', '.join(df_info['numeric_columns']) or 'none'}.",
        f"Categorical columns: {', '.join(df_info['categorical_columns']) or 'none'}.",
    ]

    if df_info["missing_values"]:
        mv = ", ".join(f"{k}:{v}" for k, v in df_info["missing_values"].items())
        lines.append(f"Missing values: {mv}.")

    if df_info.get("duplicate_rows", 0) > 0:
        lines.append(f"Duplicate rows: {df_info['duplicate_rows']}.")

    for s in stats[:5]:
        lines.append(
            f"Column '{s['column']}': mean={s['mean']}, std={s['std']}, "
            f"min={s['min']}, max={s['max']}."
        )

    for pair in correlations.get("strong_pairs", [])[:3]:
        lines.append(
            f"Strong correlation: '{pair['col_a']}' vs '{pair['col_b']}' = {pair['correlation']}."
        )

    for o in outliers[:3]:
        lines.append(
            f"Outliers in '{o['column']}': {o['outlier_count']} rows ({o['outlier_percentage']}%)."
        )

    for t in trends[:3]:
        lines.append(f"Trend in '{t['column']}': {t['direction']} (slope={t['slope']}).")

    return "\n".join(lines)
