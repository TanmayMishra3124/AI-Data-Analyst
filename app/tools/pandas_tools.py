from typing import Any, Dict, List
import pandas as pd

from app.utils.logger import get_logger

logger = get_logger(__name__)


def get_dataframe_info(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(include=["object", "category"]).columns.tolist(),
        "datetime_columns": df.select_dtypes(include=["datetime"]).columns.tolist(),
        "missing_values": {
            col: int(df[col].isna().sum())
            for col in df.columns
            if df[col].isna().sum() > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_descriptive_stats(df: pd.DataFrame) -> List[Dict[str, Any]]:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return []

    stats_list = []
    for col in numeric_df.columns:
        s = numeric_df[col].dropna()
        stats_list.append({
            "column": col,
            "mean": round(float(s.mean()), 4) if len(s) else None,
            "median": round(float(s.median()), 4) if len(s) else None,
            "std": round(float(s.std()), 4) if len(s) else None,
            "min": round(float(s.min()), 4) if len(s) else None,
            "max": round(float(s.max()), 4) if len(s) else None,
            "q25": round(float(s.quantile(0.25)), 4) if len(s) else None,
            "q75": round(float(s.quantile(0.75)), 4) if len(s) else None,
            "skewness": round(float(s.skew()), 4) if len(s) else None,
        })

    return stats_list


def get_value_counts(df: pd.DataFrame, column: str, top_n: int = 10) -> Dict[str, Any]:
    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}
    counts = df[column].value_counts().head(top_n)
    return {
        "column": column,
        "top_values": counts.to_dict(),
        "unique_count": int(df[column].nunique()),
    }


def get_column_sample(df: pd.DataFrame, column: str, n: int = 5) -> List[Any]:
    if column not in df.columns:
        return []
    return df[column].dropna().head(n).tolist()
