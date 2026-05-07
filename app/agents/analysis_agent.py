import time
from typing import Any, Dict

import pandas as pd

from app.tools.pandas_tools import get_dataframe_info, get_descriptive_stats
from app.tools.stats_tools import (
    compute_correlation_matrix,
    detect_outliers,
    get_trend_summary,
    build_analysis_summary_text,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)


def run_analysis_agent(df: pd.DataFrame) -> Dict[str, Any]:
    logger.info("Analysis Agent started.")
    t_start = time.perf_counter()

    df_info = get_dataframe_info(df)
    stats = get_descriptive_stats(df)
    correlation_result = compute_correlation_matrix(df)
    outliers = detect_outliers(df)
    trends = get_trend_summary(df)
    summary_text = build_analysis_summary_text(df_info, stats, correlation_result, outliers, trends)

    elapsed = round(time.perf_counter() - t_start, 2)
    logger.info(f"Analysis Agent completed in {elapsed}s")

    return {
        "df_info": df_info,
        "descriptive_stats": stats,
        "correlation_result": correlation_result,
        "strong_correlations": correlation_result.get("strong_pairs", []),
        "outliers": outliers,
        "trends": trends,
        "analysis_summary_text": summary_text,
        "analysis_time_seconds": elapsed,
    }
