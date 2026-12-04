from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from document_intelligence.db.session import get_db
from document_intelligence.dependencies.services import get_ingestion_service
from document_intelligence.schemas.document import DocumentUploadResponse
from document_intelligence.services.ingestion_service import IngestionService

router = APIRouter(
    prefix="/documents",
    tags=["Document Ingestion"],
)


@router.post(
    "/upload",
    summary="Upload and ingest a document",
    description="""
    Upload a PDF or TXT document for processing.

    The ingestion pipeline:
    1. Validates and saves the uploaded file.
    2. Extracts its text.
    3. Splits the text using the selected chunking strategy.
    4. Generates embeddings.
    5. Stores vectors in Qdrant.
    6. Saves document metadata in PostgreSQL.
    """,
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentUploadResponse,
    responses={
        422: {"description": "Unsupported file type or invalid document."},
        500: {"description": "Document ingestion failed."},
    },
)
async def upload_document(
    file: Annotated[
        UploadFile,
        File(description="PDF or TXT document to upload."),
    ],
    db: Annotated[Session, Depends(get_db)],
    ingestion_service: Annotated[IngestionService, Depends(get_ingestion_service)],
    chunking_strategy: Annotated[
        Literal["fixed_size", "recursive"],
        Form(
            description=(
                "Text chunking strategy: fixed_size uses token-based "
                "chunks with overlap; recursive splits text using "
                "paragraphs, sentences, and smaller separators."
            )
        ),
    ] = "fixed_size",
) -> DocumentUploadResponse:
    try:
        document = await ingestion_service.ingest(
            file=file,
            chunking_strategy=chunking_strategy,
            db=db,
        )

        return DocumentUploadResponse(
            **{
                "id": document.id,
                "original_filename": document.original_filename,
                "file_type": document.file_type,
                "file_size_bytes": document.file_size_bytes,
                "chunking_strategy": document.chunking_strategy,
                "chunk_count": document.chunk_count,
                "qdrant_collection": document.qdrant_collection,
                "status": document.status,
                "created_at": document.created_at,
                "message": "Document uploaded and processed successfully.",
            }
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed. Check the server logs.",
        ) from exc

    finally:
        await file.close()
