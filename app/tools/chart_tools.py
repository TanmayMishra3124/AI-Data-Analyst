import time
import json
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from app.utils.logger import get_logger

logger = get_logger(__name__)

_PALETTE = px.colors.qualitative.Set2


def _to_dict(fig: go.Figure) -> Dict[str, Any]:
    return json.loads(pio.to_json(fig))


def generate_histogram(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    fig = px.histogram(
        df, x=column,
        title=f"Distribution of {column}",
        color_discrete_sequence=[_PALETTE[0]],
        template="plotly_white",
        nbins=30,
    )
    fig.update_layout(xaxis_title=column, yaxis_title="Count", bargap=0.05)
    return _to_dict(fig)


def generate_bar_chart(df: pd.DataFrame, column: str, top_n: int = 15) -> Dict[str, Any]:
    counts = df[column].value_counts().head(top_n).reset_index()
    counts.columns = [column, "count"]
    fig = px.bar(
        counts, x=column, y="count",
        title=f"Top {top_n} Values — {column}",
        color="count", color_continuous_scale="Blues",
        template="plotly_white",
    )
    fig.update_layout(xaxis_title=column, yaxis_title="Count", showlegend=False)
    return _to_dict(fig)


def generate_scatter_plot(df: pd.DataFrame, x_col: str, y_col: str) -> Dict[str, Any]:
    fig = px.scatter(
        df, x=x_col, y=y_col,
        title=f"{x_col} vs {y_col}",
        opacity=0.6,
        color_discrete_sequence=[_PALETTE[2]],
        template="plotly_white",
    )
    fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
    return _to_dict(fig)


def generate_correlation_heatmap(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        fig = go.Figure()
        fig.update_layout(title="Not enough numeric columns for heatmap")
        return _to_dict(fig)

    corr = numeric_df.corr(method="pearson").round(2)
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu", zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        showscale=True,
    ))
    fig.update_layout(title="Correlation Heatmap", template="plotly_white", xaxis={"side": "bottom"})
    return _to_dict(fig)


def generate_all_charts(df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], float]:
    """
    Rule-based chart selection:
      numeric cols  → histograms (max 4)
      two numerics  → scatter plot
      categorical   → bar charts (max 2, skip high-cardinality)
      2+ numerics   → correlation heatmap
    """
    t_start = time.perf_counter()
    charts = []

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in numeric_cols[:4]:
        try:
            charts.append({"chart_type": "histogram", "title": f"Distribution of {col}", "plotly_json": generate_histogram(df, col)})
        except Exception as e:
            logger.warning(f"Histogram failed for '{col}': {e}")

    if len(numeric_cols) >= 2:
        try:
            charts.append({"chart_type": "scatter", "title": f"{numeric_cols[0]} vs {numeric_cols[1]}", "plotly_json": generate_scatter_plot(df, numeric_cols[0], numeric_cols[1])})
        except Exception as e:
            logger.warning(f"Scatter plot failed: {e}")

    for col in categorical_cols[:2]:
        try:
            if df[col].nunique() <= 50:
                charts.append({"chart_type": "bar", "title": f"Top Values — {col}", "plotly_json": generate_bar_chart(df, col)})
        except Exception as e:
            logger.warning(f"Bar chart failed for '{col}': {e}")

    if len(numeric_cols) >= 2:
        try:
            charts.append({"chart_type": "heatmap", "title": "Correlation Heatmap", "plotly_json": generate_correlation_heatmap(df)})
        except Exception as e:
            logger.warning(f"Heatmap failed: {e}")

    elapsed = round(time.perf_counter() - t_start, 2)
    logger.info(f"Chart generation complete: {len(charts)} charts in {elapsed}s")
    return charts, elapsed
