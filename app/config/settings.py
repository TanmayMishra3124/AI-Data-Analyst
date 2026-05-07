import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    MODEL_NAME: str = os.getenv("MODEL_NAME", "mistral")

    DATA_DIR: Path = BASE_DIR / os.getenv("DATA_DIR", "data")
    LOGS_DIR: Path = BASE_DIR / os.getenv("LOGS_DIR", "logs")

    APP_TITLE: str = "AI Data Analyst"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Upload CSV datasets and get AI-powered analysis, "
        "visualizations, and insights using Ollama + LangGraph."
    )

    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    MAX_SAMPLE_ROWS: int = int(os.getenv("MAX_SAMPLE_ROWS", "500"))
    CORRELATION_THRESHOLD: float = float(os.getenv("CORRELATION_THRESHOLD", "0.7"))

    API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000")

    def ensure_dirs(self) -> None:
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
