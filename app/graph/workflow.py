import time
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
from langgraph.graph import StateGraph, START, END

from app.agents.analysis_agent import run_analysis_agent
from app.agents.visualization_agent import run_visualization_agent
from app.agents.qa_agent import run_qa_agent
from app.utils.logger import get_logger

logger = get_logger(__name__)


class AgentState(TypedDict, total=False):
    # Input
    df: pd.DataFrame

    # From Analysis Agent
    df_info: Dict[str, Any]
    descriptive_stats: List[Dict[str, Any]]
    correlation_result: Dict[str, Any]
    strong_correlations: List[Dict[str, Any]]
    outliers: List[Dict[str, Any]]
    trends: List[Dict[str, Any]]
    analysis_summary_text: str
    analysis_time_seconds: float

    # From Visualization Agent
    charts: List[Dict[str, Any]]
    chart_time_seconds: float

    # From Q&A Agent
    insights: str
    llm_time_seconds: float
    ollama_available: bool


# Each node gets the full state, returns only the keys it wants to update

def analyze_node(state: AgentState) -> Dict[str, Any]:
    logger.info("LangGraph node: [analyze] — starting")
    result = run_analysis_agent(state["df"])
    logger.info("LangGraph node: [analyze] — complete")
    return result


def visualize_node(state: AgentState) -> Dict[str, Any]:
    logger.info("LangGraph node: [visualize] — starting")
    result = run_visualization_agent(state["df"])
    logger.info("LangGraph node: [visualize] — complete")
    return result


def qa_node(state: AgentState) -> Dict[str, Any]:
    logger.info("LangGraph node: [qa] — starting")
    result = run_qa_agent(state.get("analysis_summary_text", "No analysis available."))
    logger.info("LangGraph node: [qa] — complete")
    return result


def build_workflow() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("analyze", analyze_node)
    graph.add_node("visualize", visualize_node)
    graph.add_node("qa", qa_node)

    # Linear flow: analyze → visualize → qa
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "visualize")
    graph.add_edge("visualize", "qa")
    graph.add_edge("qa", END)

    logger.info("LangGraph workflow compiled: analyze → visualize → qa")
    return graph.compile()


# Build once at import time, reuse for every request
workflow = build_workflow()


def run_workflow(df: pd.DataFrame) -> AgentState:
    logger.info(f"Starting workflow for DataFrame: {df.shape[0]} rows × {df.shape[1]} cols")
    t_start = time.perf_counter()

    final_state: AgentState = workflow.invoke({"df": df})

    logger.info(f"Workflow complete in {round(time.perf_counter() - t_start, 2)}s")
    return final_state
