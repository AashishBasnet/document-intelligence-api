from functools import lru_cache

from document_intelligence.core.config import settings
from document_intelligence.repositories.booking_repository import BookingRepository
from document_intelligence.services.booking_service import BookingService
from document_intelligence.services.chunking_service import ChunkingService
from document_intelligence.services.conversation_service import (
    BookingConversationService,
)
from document_intelligence.services.embedding_service import EmbeddingService
from document_intelligence.services.extraction_service import ExtractionService
from document_intelligence.services.ingestion_service import IngestionService
from document_intelligence.services.llm_service import LLMService
from document_intelligence.services.memory_service import MemoryService
from document_intelligence.services.rag_service import RAGService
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


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService(
        embedding_service=get_embedding_service(),
        vector_service=get_vector_service(),
        memory_service=get_memory_service(),
        llm_service=get_llm_service(),
    )


@lru_cache
def get_memory_service() -> MemoryService:
    return MemoryService()


@lru_cache
def get_llm_service() -> LLMService:
    return LLMService()


@lru_cache
def get_booking_repository() -> BookingRepository:
    return BookingRepository()


@lru_cache
def get_booking_service() -> BookingService:
    return BookingService(
        booking_repository=get_booking_repository(),
    )


@lru_cache
def get_booking_conversation_service() -> BookingConversationService:
    return BookingConversationService(
        booking_service=get_booking_service(),
        memory_service=get_memory_service(),
        llm_service=get_llm_service(),
    )
