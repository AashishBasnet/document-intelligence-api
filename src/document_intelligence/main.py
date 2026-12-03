
from fastapi import FastAPI
from sqlalchemy import text

from document_intelligence.core.config import settings
from document_intelligence.db.qdrant import qdrant_client
from document_intelligence.db.redis import redis_client
from document_intelligence.db.session import engine

from document_intelligence.api.v1.endpoints.documents import router as documents_router

app = FastAPI(
    title=settings.app_name,
    description="Document ingestion and conversational RAG backend",
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict[str, object]:
    services: dict[str, str] = {}

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        services["postgresql"] = "connected"
    except Exception as exc:
        services["postgresql"] = f"error: {exc}"

    try:
        qdrant_client.get_collections()
        services["qdrant"] = "connected"
    except Exception as exc:
        services["qdrant"] = f"error: {exc}"

    try:
        redis_client.ping()
        services["redis"] = "connected"
    except Exception as exc:
        services["redis"] = f"error: {exc}"

    healthy = all(
        status == "connected"
        for status in services.values()
    )

    return {
        "status": "healthy" if healthy else "degraded",
        "services": services,
    }


app.include_router(documents_router, prefix="/api/v1")