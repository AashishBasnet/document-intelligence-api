from fastapi import FastAPI
from sqlalchemy import text

from document_intelligence.api.v1.endpoints.chat import router as chat_router
from document_intelligence.api.v1.endpoints.documents import router as documents_router
from document_intelligence.core.config import settings
from document_intelligence.db.qdrant import qdrant_client
from document_intelligence.db.redis import redis_client
from document_intelligence.db.session import engine

app = FastAPI(
    title=settings.app_name,
    description="""
    ## Document Intelligence API

    A backend API for document ingestion, semantic search,
    conversational question answering, and interview scheduling.

    ### Core capabilities

    - **Document ingestion:** Upload PDF and TXT documents.
    - **Text processing:** Fixed-size and recursive chunking.
    - **Embeddings:** Generate semantic embeddings using Sentence Transformers.
    - **Vector search:** Store and retrieve document chunks using Qdrant.
    - **Conversational RAG:** Answer questions using retrieved document context.
    - **Conversation memory:** Maintain multi-turn conversations using Redis.
    - **Interview booking:** Collect candidate details and schedule interviews
      through natural-language conversations, persisting confirmed bookings
      in PostgreSQL.
    """,
    version="1.0.0",
    openapi_tags=[
        {
            "name": "Document Ingestion",
            "description": "Upload and process PDF and TXT documents.",
        },
        {
            "name": "Conversational RAG",
            "description": (
                "Retrieve document context, ask questions, "
                "maintain conversations, and schedule interviews."
            ),
        },
    ],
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

    healthy = all(status == "connected" for status in services.values())

    return {
        "status": "healthy" if healthy else "degraded",
        "services": services,
    }


app.include_router(documents_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
