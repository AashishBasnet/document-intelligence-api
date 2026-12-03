from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    original_filename: str
    file_type: Literal["pdf", "txt"]
    file_size_bytes: int
    chunking_strategy: Literal["fixed_size", "recursive"]
    chunk_count: int
    qdrant_collection: str
    status: Literal["uploaded", "processing", "processed", "failed"]
    created_at: datetime
    message: str