from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi import UploadFile

import document_intelligence.services.ingestion_service as ingestion_module
from document_intelligence.core.config import settings
from document_intelligence.services.ingestion_service import IngestionService


@pytest.fixture
def ingestion_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))

    extraction_service = MagicMock()
    chunking_service = MagicMock()
    embedding_service = MagicMock()
    vector_service = MagicMock()
    repository = MagicMock()

    document = SimpleNamespace(
        id=uuid4(),
        status="processing",
        chunk_count=0,
        qdrant_collection="documents",
        error_message=None,
    )

    def create_document(**kwargs: object) -> SimpleNamespace:
        for key, value in kwargs.items():
            setattr(document, key, value)
        return document

    def mark_processed(
        document_id: UUID,
        chunk_count: int,
    ) -> SimpleNamespace:
        document.status = "processed"
        document.chunk_count = chunk_count
        return document

    def mark_failed(
        document_id: UUID,
        error_message: str,
    ) -> None:
        document.status = "failed"
        document.error_message = error_message

    repository.create.side_effect = lambda doc: doc
    repository.mark_processed.side_effect = mark_processed
    repository.mark_failed.side_effect = mark_failed

    monkeypatch.setattr(
        ingestion_module,
        "Document",
        create_document,
    )
    monkeypatch.setattr(
        ingestion_module,
        "DocumentRepository",
        lambda db: repository,
    )

    service = IngestionService(
        extraction_service=extraction_service,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        vector_service=vector_service,
    )

    return SimpleNamespace(
        service=service,
        extraction=extraction_service,
        chunking=chunking_service,
        embedding=embedding_service,
        vector=vector_service,
        repository=repository,
        document=document,
    )


def create_upload_file(
    filename: str = "sample.txt",
    content: bytes = b"Sample document content.",
) -> UploadFile:
    return UploadFile(
        file=BytesIO(content),
        filename=filename,
    )


@pytest.mark.asyncio
async def test_ingest_document_success(
    ingestion_setup: SimpleNamespace,
) -> None:
    setup = ingestion_setup

    setup.extraction.extract_text.return_value = (
        "This is sample extracted document text."
    )
    setup.chunking.chunk_text.return_value = [
        "First document chunk.",
        "Second document chunk.",
    ]
    setup.embedding.generate_embeddings.return_value = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    file = create_upload_file()

    try:
        result = await setup.service.ingest(
            file=file,
            chunking_strategy="recursive",
            db=MagicMock(),
        )
    finally:
        await file.close()

    assert result.status == "processed"
    assert result.chunk_count == 2
    assert result.original_filename == "sample.txt"
    assert result.file_type == "txt"
    assert result.file_size_bytes == len(b"Sample document content.")

    setup.repository.create.assert_called_once()
    setup.extraction.extract_text.assert_called_once()
    setup.chunking.chunk_text.assert_called_once()
    setup.embedding.generate_embeddings.assert_called_once()
    setup.vector.create_collection.assert_called_once()
    setup.vector.store_embeddings.assert_called_once()
    setup.repository.mark_processed.assert_called_once()

    assert result.storage_path
    assert setup.vector.store_embeddings.call_args.kwargs["chunks"] == [
        "First document chunk.",
        "Second document chunk.",
    ]


@pytest.mark.asyncio
async def test_ingest_rejects_unsupported_file_type(
    ingestion_setup: SimpleNamespace,
) -> None:
    setup = ingestion_setup
    file = create_upload_file(filename="sample.docx")

    try:
        with pytest.raises(
            ValueError,
            match="Only PDF and TXT files are supported",
        ):
            await setup.service.ingest(
                file=file,
                chunking_strategy="fixed_size",
                db=MagicMock(),
            )
    finally:
        await file.close()

    setup.repository.create.assert_not_called()
    setup.extraction.extract_text.assert_not_called()


@pytest.mark.asyncio
async def test_ingest_rejects_empty_upload(
    ingestion_setup: SimpleNamespace,
) -> None:
    setup = ingestion_setup
    file = create_upload_file(content=b"")

    try:
        with pytest.raises(
            ValueError,
            match="Uploaded file is empty",
        ):
            await setup.service.ingest(
                file=file,
                chunking_strategy="fixed_size",
                db=MagicMock(),
            )
    finally:
        await file.close()

    setup.repository.create.assert_not_called()


@pytest.mark.asyncio
async def test_ingest_fails_when_document_has_no_extractable_text(
    ingestion_setup: SimpleNamespace,
) -> None:
    setup = ingestion_setup
    setup.extraction.extract_text.return_value = "   "

    file = create_upload_file()

    try:
        with pytest.raises(
            ValueError,
            match="No extractable text found",
        ):
            await setup.service.ingest(
                file=file,
                chunking_strategy="recursive",
                db=MagicMock(),
            )
    finally:
        await file.close()

    assert setup.document.status == "failed"
    assert "No extractable text found" in setup.document.error_message

    setup.vector.delete_document.assert_called_once_with(str(setup.document.id))
    setup.repository.mark_failed.assert_called_once()


@pytest.mark.asyncio
async def test_ingest_cleans_up_when_vector_storage_fails(
    ingestion_setup: SimpleNamespace,
) -> None:
    setup = ingestion_setup

    setup.extraction.extract_text.return_value = "Some document content."
    setup.chunking.chunk_text.return_value = ["Some document content."]
    setup.embedding.generate_embeddings.return_value = [[0.1, 0.2]]
    setup.vector.store_embeddings.side_effect = RuntimeError("Vector storage failed.")

    file = create_upload_file()

    try:
        with pytest.raises(
            RuntimeError,
            match="Vector storage failed",
        ):
            await setup.service.ingest(
                file=file,
                chunking_strategy="fixed_size",
                db=MagicMock(),
            )
    finally:
        await file.close()

    assert setup.document.status == "failed"
    assert setup.document.error_message == "Vector storage failed."

    setup.vector.delete_document.assert_called_once_with(str(setup.document.id))
    setup.repository.mark_failed.assert_called_once()
