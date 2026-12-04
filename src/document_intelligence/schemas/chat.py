from typing import Literal

from pydantic import BaseModel, Field


class ChatRetrievalRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question used to search the uploaded documents.",
        examples=["What is Retrieval-Augmented Generation?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of relevant document chunks to retrieve.",
        examples=[5],
    )


class RetrievedChunk(BaseModel):
    id: str | int = Field(description="Unique vector point identifier.")
    score: float = Field(description="Semantic similarity score.")
    document_id: str | None = Field(description="Source document identifier.")
    filename: str | None = Field(description="Source document filename.")
    chunk_index: int | None = Field(description="Position of the chunk.")
    text: str | None = Field(description="Retrieved document text.")


class ChatRetrievalResponse(BaseModel):
    question: str = Field(description="Original retrieval question.")
    results: list[RetrievedChunk] = Field(description="Retrieved document chunks.")
    total_results: int = Field(description="Number of chunks returned.")


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="User message or question.",
        examples=[
            "What is Retrieval-Augmented Generation?",
            "I would like to schedule an interview.",
        ],
    )
    conversation_id: str | None = Field(
        default=None,
        description=("Existing conversation ID. Omit to create a new conversation."),
        examples=["7dbd0caa-4d46-4571-87ba-e98c722c700a"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant document chunks to retrieve.",
        examples=[5],
    )


class ChatResponse(BaseModel):
    conversation_id: str = Field(
        description="Identifier used to maintain conversation continuity."
    )
    question: str = Field(description="Original user message.")
    answer: str = Field(description="Assistant's response.")
    response_type: Literal["rag", "booking"] = Field(
        default="rag",
        description="Indicates whether the response came from RAG or booking.",
    )
    booking_id: str | None = Field(
        default=None, description="Booking identifier when an interview is confirmed."
    )
    sources: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Document chunks used to generate a RAG response.",
    )
