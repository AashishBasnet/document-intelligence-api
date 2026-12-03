from document_intelligence.core.config import settings
from functools import lru_cache

from document_intelligence.services.chunking_service import ChunkingService
from document_intelligence.services.embedding_service import EmbeddingService
from document_intelligence.services.extraction_service import ExtractionService
from document_intelligence.services.ingestion_service import IngestionService
from document_intelligence.services.vector_service import VectorService


@lru_cache
def get_extraction_service() -> ExtractionService:
    return ExtractionService()


@lru_cache
def get_chunking_service() -> ChunkingService:
    return ChunkingService()


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService(model_name=settings.embedding_model)


@lru_cache
def get_vector_service() -> VectorService:
    return VectorService(collection_name="documents")


@lru_cache
def get_ingestion_service() -> IngestionService:
    return IngestionService(
        extraction_service=get_extraction_service(),
        chunking_service=get_chunking_service(),
        embedding_service=get_embedding_service(),
        vector_service=get_vector_service(),
    )