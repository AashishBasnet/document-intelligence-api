from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile
from sqlalchemy.orm import Session

from document_intelligence.core.config import settings
from document_intelligence.models.document import Document
from document_intelligence.repositories.document_repository import (
    DocumentRepository,
)
from document_intelligence.services.chunking_service import (
    ChunkingService,
    ChunkingStrategy,
)
from document_intelligence.services.embedding_service import EmbeddingService
from document_intelligence.services.extraction_service import ExtractionService
from document_intelligence.services.vector_service import VectorService


class IngestionService:
    def __init__(
        self,
        extraction_service: ExtractionService,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        vector_service: VectorService,
    ) -> None:
        self.upload_dir = Path(settings.upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        self.extraction_service = extraction_service
        self.chunking_service = chunking_service
        self.embedding_service = embedding_service
        self.vector_service = vector_service

    async def save_file(self, file: UploadFile) -> tuple[str, int]:
        extension = Path(file.filename or "").suffix.lower()

        filename = f"{uuid4()}{extension}"
        file_path = self.upload_dir / filename

        content = await file.read()

        if not content:
            raise ValueError("Uploaded file is empty.")

        file_path.write_bytes(content)

        return str(file_path), len(content)

    async def ingest(
        self,
        file: UploadFile,
        chunking_strategy: ChunkingStrategy,
        db: Session,
    ) -> Document:
        original_filename = Path(
            file.filename or "uploaded_file"
        ).name[:255]

        extension = Path(original_filename).suffix.lower()

        if extension not in {".pdf", ".txt"}:
            raise ValueError("Only PDF and TXT files are supported.")

        file_path, file_size = await self.save_file(file)

        repository = DocumentRepository(db)

        document = Document(
            original_filename=original_filename,
            file_type=extension.lstrip("."),
            storage_path=file_path,
            file_size_bytes=file_size,
            chunking_strategy=chunking_strategy,
            status="processing",
        )

        try:
            document = repository.create(document)

        except Exception:
            Path(file_path).unlink(missing_ok=True)
            raise

        try:
            # 1. Extract text from the uploaded file.
            extracted_text = self.extraction_service.extract_text(file_path)

            if not extracted_text.strip():
                raise ValueError("No extractable text found in the document.")

            # 2. Split the extracted text into chunks.
            chunks = self.chunking_service.chunk_text(
                text=extracted_text,
                strategy=chunking_strategy,
            )

            if not chunks:
                raise ValueError("Document processing produced no chunks.")

            # 3. Generate embeddings for all chunks.
            embeddings = self.embedding_service.generate_embeddings(chunks)

            # 4. Ensure that the Qdrant collection exists.
            self.vector_service.create_collection()

            # 5. Store the chunks and their embeddings in Qdrant.
            self.vector_service.store_embeddings(
                document_id=str(document.id),
                filename=original_filename,
                chunks=chunks,
                embeddings=embeddings,
            )

            # 6. Update the SQL metadata after successful vector storage.
            document = repository.mark_processed(
                document_id=document.id,
                chunk_count=len(chunks),
            )

            return document

        except Exception as exc:
            # Try to remove any vectors stored for this document.
            try:
                self.vector_service.delete_document(str(document.id))
            except Exception:
                pass

            # Preserve the failed document record for troubleshooting.
            try:
                repository.mark_failed(
                    document_id=document.id,
                    error_message=str(exc),
                )
            except Exception:
                db.rollback()

            raise