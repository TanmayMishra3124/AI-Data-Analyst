from datetime import datetime

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config.settings import settings
from app.graph.workflow import run_workflow
from app.agents.qa_agent import answer_question
from app.models.schemas import (
    AnalysisResult, AnalyzeRequest, AnalyzeResponse,
    ChatRequest, ChatResponse, ChartData, CorrelationPair,
    DescriptiveStats, HealthResponse, UploadResponse,
)
from app.services.data_service import data_service
from app.services.llm_service import llm_service
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    ollama_ok = llm_service.is_available()
    status = "healthy" if ollama_ok else "degraded"
    logger.info(f"Health check: status={status}, ollama={ollama_ok}")
    return HealthResponse(
        status=status,
        ollama_available=ollama_ok,
        model=settings.MODEL_NAME,
        version=settings.APP_VERSION,
        timestamp=datetime.now().isoformat(),
    )


@router.post("/upload", response_model=UploadResponse, tags=["Dataset"])
def upload_dataset(file: UploadFile = File(...)) -> UploadResponse:
    logger.info(f"Upload request received: {file.filename}")
    try:
        file_bytes = file.file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read file: {e}")

    success, message, metadata = data_service.save_dataset(file_bytes, file.filename or "upload.csv")
    if not success:
        return UploadResponse(success=False, message=message)

    logger.info(f"Upload successful: {metadata.dataset_id} | {metadata.rows} rows")
    return UploadResponse(success=True, message=message, metadata=metadata)


@router.post("/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
def analyze_dataset(request: AnalyzeRequest) -> AnalyzeResponse:
    logger.info(f"Analyze request: dataset_id={request.dataset_id}")

    df = data_service.load_dataset(request.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found. Please upload again.")

    try:
        state = run_workflow(df)
    except Exception as e:
        logger.error(f"Workflow failed for {request.dataset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    result = AnalysisResult(
        dataset_id=request.dataset_id,
        descriptive_stats=[DescriptiveStats(**s) for s in state.get("descriptive_stats", [])],
        strong_correlations=[CorrelationPair(**p) for p in state.get("strong_correlations", [])],
        charts=[
            ChartData(chart_type=c["chart_type"], title=c["title"], plotly_json=c["plotly_json"])
            for c in state.get("charts", [])
        ],
        insights=state.get("insights", "No insights available."),
        analysis_time_seconds=state.get("analysis_time_seconds", 0.0),
        chart_time_seconds=state.get("chart_time_seconds", 0.0),
        llm_time_seconds=state.get("llm_time_seconds", 0.0),
        ollama_available=state.get("ollama_available", False),
    )

    logger.info(
        f"Analysis complete: {len(result.charts)} charts | "
        f"analysis={result.analysis_time_seconds}s | "
        f"charts={result.chart_time_seconds}s | "
        f"llm={result.llm_time_seconds}s"
    )
    return AnalyzeResponse(success=True, message="Analysis complete.", result=result)


@router.post("/chat", response_model=ChatResponse, tags=["Q&A"])
def chat(request: ChatRequest) -> ChatResponse:
    logger.info(f"Chat request: dataset_id={request.dataset_id} | q={request.question[:60]}…")

    df = data_service.load_dataset(request.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    # Rebuild summary text so the chat endpoint doesn't need a cached analysis state
    from app.tools.pandas_tools import get_dataframe_info, get_descriptive_stats
    from app.tools.stats_tools import (
        compute_correlation_matrix, detect_outliers,
        get_trend_summary, build_analysis_summary_text,
    )
    summary = build_analysis_summary_text(
        get_dataframe_info(df),
        get_descriptive_stats(df),
        compute_correlation_matrix(df),
        detect_outliers(df),
        get_trend_summary(df),
    )

    history_dicts = [{"role": m.role, "content": m.content} for m in request.chat_history]
    result = answer_question(request.question, summary, history_dicts)

    return ChatResponse(
        success=True,
        answer=result["answer"],
        llm_time_seconds=result["llm_time_seconds"],
        ollama_available=result["ollama_available"],
    )
