import logging
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from document_intelligence.db.session import get_db
from document_intelligence.dependencies.services import (
    get_booking_conversation_service,
    get_rag_service,
)
from document_intelligence.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatRetrievalRequest,
    ChatRetrievalResponse,
)
from document_intelligence.services.conversation_service import (
    BookingConversationService,
)
from document_intelligence.services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Conversational RAG"],
)


@router.post(
    "/retrieve",
    summary="Retrieve relevant document chunks",
    description="""
    Perform semantic search over previously ingested documents.

    The question is embedded using the configured Sentence Transformer
    model, and Qdrant returns the most relevant document chunks.
    This endpoint is useful for inspecting retrieval results
    independently of the conversational RAG pipeline.
    """,
    response_model=ChatRetrievalResponse,
    status_code=status.HTTP_200_OK,
    responses={
        422: {"description": "Invalid retrieval request."},
        500: {"description": "Document retrieval failed."},
    },
)
def retrieve_documents(
    request: ChatRetrievalRequest,
    rag_service: Annotated[RAGService, Depends(get_rag_service)],
) -> ChatRetrievalResponse:
    try:
        results = rag_service.retrieve(
            question=request.question,
            limit=request.top_k,
        )

        return ChatRetrievalResponse(
            question=request.question,
            results=results,
            total_results=len(results),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Document retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document retrieval failed. Check the server logs.",
        ) from exc


@router.post(
    "/",
    summary="Chat with documents and schedule interviews",
    description="""
    Send a message to the conversational assistant.

    The API supports two types of interactions:

    **1. Document question answering**
    - Retrieves relevant document chunks from Qdrant.
    - Uses conversation history stored in Redis.
    - Generates a context-aware answer using the configured LLM.
    - Returns the answer along with its retrieved sources.

    **2. Interview booking**
    - Detects interview scheduling requests.
    - Collects the candidate's name, email, date, and time.
    - Requests confirmation before creating the booking.
    - Persists confirmed bookings in PostgreSQL.

    Supply an existing conversation_id to continue a conversation.
    Omit it to start a new conversation.
    """,
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    responses={
        422: {"description": "Invalid chat request."},
        500: {"description": "Chat processing failed."},
    },
)
def chat(
    request: ChatRequest,
    rag_service: Annotated[RAGService, Depends(get_rag_service)],
    booking_service: Annotated[
        BookingConversationService,
        Depends(get_booking_conversation_service),
    ],
    db: Annotated[Session, Depends(get_db)],
) -> ChatResponse:
    # Reuse the supplied conversation ID or create a new one.
    conversation_id = request.conversation_id or str(uuid4())

    try:
        # First, check whether this message belongs to an interview booking.
        booking_result = booking_service.handle_message(
            db=db,
            conversation_id=conversation_id,
            message=request.question,
        )

        if booking_result is not None:
            return ChatResponse(
                conversation_id=conversation_id,
                question=request.question,
                answer=booking_result["message"],
                response_type="booking",
                booking_id=booking_result.get("booking_id"),
                sources=[],
            )

        # If it is not a booking message, process it through the RAG pipeline.
        rag_result = rag_service.chat(
            question=request.question,
            conversation_id=conversation_id,
            limit=request.top_k,
        )

        rag_result["conversation_id"] = conversation_id
        rag_result["response_type"] = "rag"
        rag_result["booking_id"] = None

        return ChatResponse(**rag_result)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat processing failed. Check the server logs.",
        ) from exc
