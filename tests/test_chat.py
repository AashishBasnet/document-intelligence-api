from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import document_intelligence.api.v1.endpoints.chat as chat_endpoint
from document_intelligence.db.session import get_db
from document_intelligence.dependencies.services import (
    get_booking_conversation_service,
    get_rag_service,
)
from document_intelligence.main import app


@pytest.fixture
def api_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[SimpleNamespace]:
    rag_service = MagicMock()
    booking_service = MagicMock()
    db = MagicMock()

    monkeypatch.setitem(
        app.dependency_overrides,
        get_rag_service,
        lambda: rag_service,
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_booking_conversation_service,
        lambda: booking_service,
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_db,
        lambda: db,
    )

    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client,
            rag_service=rag_service,
            booking_service=booking_service,
            db=db,
        )


def test_chat_routes_to_rag(api_client: SimpleNamespace) -> None:
    api_client.booking_service.handle_message.return_value = None

    api_client.rag_service.chat.return_value = {
        "conversation_id": "conversation-123",
        "question": "What is RAG?",
        "answer": "RAG combines retrieval with generation.",
        "sources": [
            {
                "id": "chunk-1",
                "score": 0.9,
                "document_id": "document-1",
                "filename": "rag.txt",
                "chunk_index": 0,
                "text": "RAG combines retrieval with generation.",
            }
        ],
    }

    response = api_client.client.post(
        "/api/v1/chat/",
        json={
            "question": "What is RAG?",
            "conversation_id": "conversation-123",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["conversation_id"] == "conversation-123"
    assert data["response_type"] == "rag"
    assert data["answer"] == "RAG combines retrieval with generation."
    assert len(data["sources"]) == 1

    api_client.booking_service.handle_message.assert_called_once_with(
        db=api_client.db,
        conversation_id="conversation-123",
        message="What is RAG?",
    )

    api_client.rag_service.chat.assert_called_once_with(
        question="What is RAG?",
        conversation_id="conversation-123",
        limit=3,
    )


def test_chat_generates_conversation_id(
    api_client: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated_id = UUID("12345678-1234-5678-1234-567812345678")
    monkeypatch.setattr(chat_endpoint, "uuid4", lambda: generated_id)

    api_client.booking_service.handle_message.return_value = None

    api_client.rag_service.chat.return_value = {
        "conversation_id": "placeholder",
        "question": "Explain embeddings.",
        "answer": "Embeddings represent text as vectors.",
        "sources": [],
    }

    response = api_client.client.post(
        "/api/v1/chat/",
        json={"question": "Explain embeddings."},
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == str(generated_id)

    api_client.rag_service.chat.assert_called_once_with(
        question="Explain embeddings.",
        conversation_id=str(generated_id),
        limit=5,
    )


def test_chat_routes_to_booking(
    api_client: SimpleNamespace,
) -> None:
    api_client.booking_service.handle_message.return_value = {
        "message": "Your interview has been successfully booked.",
        "booking_id": "booking-123",
    }

    response = api_client.client.post(
        "/api/v1/chat/",
        json={
            "question": "Confirm my interview booking.",
            "conversation_id": "conversation-123",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["response_type"] == "booking"
    assert data["booking_id"] == "booking-123"
    assert data["answer"] == "Your interview has been successfully booked."
    assert data["sources"] == []

    api_client.rag_service.chat.assert_not_called()


def test_retrieve_documents(
    api_client: SimpleNamespace,
) -> None:
    api_client.rag_service.retrieve.return_value = [
        {
            "id": "chunk-1",
            "score": 0.95,
            "document_id": "document-1",
            "filename": "rag.txt",
            "chunk_index": 0,
            "text": "Retrieval-Augmented Generation.",
        }
    ]

    response = api_client.client.post(
        "/api/v1/chat/retrieve",
        json={
            "question": "What is RAG?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["question"] == "What is RAG?"
    assert data["total_results"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["filename"] == "rag.txt"

    api_client.rag_service.retrieve.assert_called_once_with(
        question="What is RAG?",
        limit=3,
    )


def test_retrieve_documents_invalid_question(
    api_client: SimpleNamespace,
) -> None:
    api_client.rag_service.retrieve.side_effect = ValueError(
        "Question cannot be empty."
    )

    response = api_client.client.post(
        "/api/v1/chat/retrieve",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Question cannot be empty."


def test_chat_invalid_question(
    api_client: SimpleNamespace,
) -> None:
    api_client.booking_service.handle_message.return_value = None
    api_client.rag_service.chat.side_effect = ValueError("Question cannot be empty.")

    response = api_client.client.post(
        "/api/v1/chat/",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Question cannot be empty."


def test_chat_rejects_invalid_request(
    api_client: SimpleNamespace,
) -> None:
    response = api_client.client.post(
        "/api/v1/chat/",
        json={
            "question": "",
        },
    )

    assert response.status_code == 422
    api_client.rag_service.chat.assert_not_called()
    api_client.booking_service.handle_message.assert_not_called()
