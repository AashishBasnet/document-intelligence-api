from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from sqlalchemy.orm import Session

from document_intelligence.models.booking import Booking
from document_intelligence.services.booking_service import BookingService
from document_intelligence.services.conversation_service import (
    BookingConversationService,
)


@pytest.fixture
def db() -> MagicMock:
    return MagicMock(spec=Session)


@pytest.fixture
def booking_repository() -> MagicMock:
    return MagicMock()


@pytest.fixture
def booking_service(booking_repository: MagicMock) -> BookingService:
    return BookingService(booking_repository)


@pytest.fixture
def future_datetime() -> datetime:
    return datetime.now(UTC) + timedelta(days=7)


def test_create_booking_success(
    db: MagicMock,
    booking_repository: MagicMock,
    booking_service: BookingService,
    future_datetime: datetime,
) -> None:
    booking_repository.create.side_effect = lambda db, booking: booking

    result = booking_service.create_booking(
        db=db,
        candidate_name="  Alex Morgan  ",
        candidate_email="  ALEX@EXAMPLE.COM  ",
        scheduled_at=future_datetime,
    )

    assert isinstance(result, Booking)
    assert result.candidate_name == "Alex Morgan"
    assert result.candidate_email == "alex@example.com"
    assert result.scheduled_at == future_datetime
    assert result.status == "confirmed"
    booking_repository.create.assert_called_once()


def test_create_booking_rejects_empty_name(
    db: MagicMock,
    booking_service: BookingService,
    future_datetime: datetime,
) -> None:
    with pytest.raises(ValueError, match="Candidate name cannot be empty"):
        booking_service.create_booking(db, "   ", "alex@example.com", future_datetime)


def test_create_booking_rejects_empty_email(
    db: MagicMock,
    booking_service: BookingService,
    future_datetime: datetime,
) -> None:
    with pytest.raises(ValueError, match="Candidate email cannot be empty"):
        booking_service.create_booking(db, "Alex Morgan", "   ", future_datetime)


def test_create_booking_rejects_naive_datetime(
    db: MagicMock,
    booking_service: BookingService,
) -> None:
    naive_datetime = datetime.now()

    with pytest.raises(ValueError, match="must include timezone"):
        booking_service.create_booking(
            db, "Alex Morgan", "alex@example.com", naive_datetime
        )


def test_create_booking_rejects_past_datetime(
    db: MagicMock,
    booking_service: BookingService,
) -> None:
    past_datetime = datetime.now(UTC) - timedelta(days=1)

    with pytest.raises(ValueError, match="must be in the future"):
        booking_service.create_booking(
            db, "Alex Morgan", "alex@example.com", past_datetime
        )


@pytest.fixture
def memory_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def llm_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def conversation_service(
    booking_service: BookingService,
    memory_service: MagicMock,
    llm_service: MagicMock,
) -> BookingConversationService:
    return BookingConversationService(
        booking_service=booking_service,
        memory_service=memory_service,
        llm_service=llm_service,
    )


def test_normal_message_continues_to_rag(
    db: MagicMock,
    conversation_service: BookingConversationService,
    memory_service: MagicMock,
    llm_service: MagicMock,
) -> None:
    memory_service.get_booking_state.return_value = None
    llm_service.analyze_booking_message.return_value = {
        "intent": "other",
        "candidate_name": None,
        "candidate_email": None,
        "date_text": None,
        "time_text": None,
    }

    result = conversation_service.handle_message(
        db, "conversation-1", "What is machine learning?"
    )

    assert result is None
    memory_service.save_booking_state.assert_not_called()


def test_booking_requests_missing_details(
    db: MagicMock,
    conversation_service: BookingConversationService,
    memory_service: MagicMock,
    llm_service: MagicMock,
) -> None:
    memory_service.get_booking_state.return_value = None
    llm_service.analyze_booking_message.return_value = {
        "intent": "booking",
        "candidate_name": None,
        "candidate_email": None,
        "date_text": None,
        "time_text": None,
    }

    result = conversation_service.handle_message(
        db, "conversation-1", "I want to schedule an interview."
    )

    assert result is not None
    assert result["type"] == "booking_incomplete"
    assert "full name" in result["message"]
    memory_service.save_booking_state.assert_called_once()


def test_booking_cancellation_clears_state(
    db: MagicMock,
    conversation_service: BookingConversationService,
    memory_service: MagicMock,
    llm_service: MagicMock,
) -> None:
    memory_service.get_booking_state.return_value = {
        "status": "collecting",
        "candidate_name": "Alex Morgan",
    }

    result = conversation_service.handle_message(db, "conversation-1", "cancel")

    assert result is not None
    assert result["type"] == "booking_cancelled"
    memory_service.clear_booking_state.assert_called_once_with("conversation-1")
    llm_service.analyze_booking_message.assert_not_called()


def test_booking_confirmation_saves_booking(
    db: MagicMock,
    booking_repository: MagicMock,
    booking_service: BookingService,
    conversation_service: BookingConversationService,
    memory_service: MagicMock,
    llm_service: MagicMock,
    future_datetime: datetime,
) -> None:
    state = {
        "status": "awaiting_confirmation",
        "candidate_name": "Alex Morgan",
        "candidate_email": "alex@example.com",
        "date_text": "December 11",
        "time_text": "2:30 PM",
        "scheduled_at": future_datetime.isoformat(),
    }

    memory_service.get_booking_state.return_value = state
    llm_service.analyze_booking_message.return_value = {
        "intent": "booking",
        "candidate_name": None,
        "candidate_email": None,
        "date_text": None,
        "time_text": None,
    }

    booking_repository.create.side_effect = lambda db, booking: booking

    result = conversation_service.handle_message(db, "conversation-1", "confirm")

    assert result is not None
    assert result["type"] == "booking_confirmed"
    assert result["message"] == "Your interview has been successfully booked."
    assert result["booking_id"]
    booking_repository.create.assert_called_once()
    memory_service.clear_booking_state.assert_called_once_with("conversation-1")
