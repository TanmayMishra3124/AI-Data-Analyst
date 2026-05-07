from typing import Any, Dict

import pandas as pd

from app.tools.chart_tools import generate_all_charts
from app.utils.logger import get_logger

logger = get_logger(__name__)


def run_visualization_agent(df: pd.DataFrame) -> Dict[str, Any]:
    logger.info("Visualization Agent started.")
    try:
        charts, elapsed = generate_all_charts(df)
        logger.info(f"Visualization Agent completed: {len(charts)} charts in {elapsed}s")
        return {"charts": charts, "chart_time_seconds": elapsed}
    except Exception as e:
        logger.error(f"Visualization Agent error: {e}", exc_info=True)
        return {"charts": [], "chart_time_seconds": 0.0}
