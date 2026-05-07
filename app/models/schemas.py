from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    non_null_count: int
    null_count: int
    null_percentage: float


class DatasetMetadata(BaseModel):
    filename: str
    upload_timestamp: str
    rows: int
    columns: int
    column_info: List[ColumnInfo]
    file_size_kb: float
    dataset_id: str


class UploadResponse(BaseModel):
    success: bool
    message: str
    metadata: Optional[DatasetMetadata] = None


class DescriptiveStats(BaseModel):
    column: str
    mean: Optional[float] = None
    median: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    q25: Optional[float] = None
    q75: Optional[float] = None


class CorrelationPair(BaseModel):
    col_a: str
    col_b: str
    correlation: float


class ChartData(BaseModel):
    chart_type: str
    title: str
    plotly_json: Dict[str, Any]


class AnalysisResult(BaseModel):
    dataset_id: str
    descriptive_stats: List[DescriptiveStats]
    strong_correlations: List[CorrelationPair]
    charts: List[ChartData]
    insights: str
    analysis_time_seconds: float
    chart_time_seconds: float
    llm_time_seconds: float
    ollama_available: bool


class AnalyzeRequest(BaseModel):
    dataset_id: str


class AnalyzeResponse(BaseModel):
    success: bool
    message: str
    result: Optional[AnalysisResult] = None


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ChatRequest(BaseModel):
    dataset_id: str
    question: str
    # Client sends the full history each request so the backend stays stateless
    chat_history: List[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    success: bool
    answer: str
    llm_time_seconds: float
    ollama_available: bool


class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    model: str
    version: str
    timestamp: str
