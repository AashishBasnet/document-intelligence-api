from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from document_intelligence.models.document import Document


class DocumentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, document: Document) -> Document:
        self.db.add(document)
        self.db.commit()
        self.db.refresh(document)
        return document

    def get_by_id(self, document_id: UUID) -> Document | None:
        statement = select(Document).where(Document.id == document_id)
        return self.db.scalar(statement)

    def mark_processed(
        self,
        document_id: UUID,
        chunk_count: int,
    ) -> Document:
        document = self.get_by_id(document_id)

        if document is None:
            raise ValueError("Document record not found.")

        document.status = "processed"
        document.chunk_count = chunk_count
        document.error_message = None

        self.db.commit()
        self.db.refresh(document)

        return document

    def mark_failed(
        self,
        document_id: UUID,
        error_message: str,
    ) -> None:
        self.db.rollback()

        document = self.get_by_id(document_id)

        if document is None:
            return

        document.status = "failed"
        document.error_message = error_message[:5000]

        self.db.commit()
