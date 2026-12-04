from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentUploadResponse(BaseModel):
    """Response returned after a document has been ingested."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID = Field(description="Unique document identifier.")
    original_filename: str = Field(description="Original uploaded filename.")
    file_type: Literal["pdf", "txt"] = Field(description="Uploaded document format.")
    file_size_bytes: int = Field(description="Document size in bytes.")
    chunking_strategy: Literal["fixed_size", "recursive"] = Field(
        description="Chunking strategy used during ingestion."
    )
    chunk_count: int = Field(description="Number of chunks generated.")
    qdrant_collection: str = Field(
        description="Qdrant collection containing the document vectors."
    )
    status: Literal["uploaded", "processing", "processed", "failed"] = Field(
        description="Document ingestion status."
    )
    created_at: datetime = Field(description="Document upload timestamp.")
    message: str = Field(description="Ingestion result message.")
