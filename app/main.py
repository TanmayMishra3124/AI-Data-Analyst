from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="")


@app.on_event("startup")
def on_startup() -> None:
    from app.services.llm_service import llm_service

    logger.info("=" * 60)
    logger.info(f"🚀 {settings.APP_TITLE} v{settings.APP_VERSION} starting up")
    logger.info(f"   Ollama URL : {settings.OLLAMA_BASE_URL}")
    logger.info(f"   Model      : {settings.MODEL_NAME}")
    logger.info(f"   Data dir   : {settings.DATA_DIR}")
    logger.info(f"   Logs dir   : {settings.LOGS_DIR}")

    if llm_service.is_available():
        logger.info("   Ollama     : ✅ reachable — AI features enabled")
    else:
        logger.warning("   Ollama     : ⚠️  not reachable — stats and charts still work")

    logger.info("=" * 60)


@app.on_event("shutdown")
def on_shutdown() -> None:
    logger.info(f"{settings.APP_TITLE} shutting down.")


@app.get("/", tags=["System"])
def root():
    return {
        "message": f"Welcome to {settings.APP_TITLE}",
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
