from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from document_intelligence.schemas.booking import BookingCreate
from document_intelligence.services.booking_service import BookingService
from document_intelligence.services.llm_service import LLMService
from document_intelligence.services.memory_service import MemoryService


class BookingConversationService:
    def __init__(
        self,
        booking_service: BookingService,
        memory_service: MemoryService,
        llm_service: LLMService,
    ) -> None:
        self.booking_service = booking_service
        self.memory_service = memory_service
        self.llm_service = llm_service

    def handle_message(
        self,
        db: Session,
        conversation_id: str,
        message: str,
    ) -> dict[str, Any] | None:

        state = self.memory_service.get_booking_state(conversation_id)
        booking_active = state is not None

        # Handle cancellation before invoking the LLM.
        if booking_active and self._is_cancellation(message):
            self.memory_service.clear_booking_state(conversation_id)
            return {
                "type": "booking_cancelled",
                "message": "Your interview booking process has been cancelled.",
            }

        # Extract booking intent and details.
        extracted = self.llm_service.analyze_booking_message(
            message=message,
            booking_active=booking_active,
            existing_state=state,
        )

        # Let normal messages continue through RAG.
        if extracted["intent"] == "other" and not booking_active:
            return None

        # Initialize booking state.
        if state is None:
            state = {
                "status": "collecting",
                "candidate_name": None,
                "candidate_email": None,
                "date_text": None,
                "time_text": None,
                "scheduled_at": None,
            }

        # Confirmation is handled separately from extraction.
        if state["status"] == "awaiting_confirmation" and self._is_confirmation(
            message
        ):
            return self._confirm_booking(
                db=db,
                conversation_id=conversation_id,
                state=state,
            )

        # Update fields only when new information is provided.
        for field in (
            "candidate_name",
            "candidate_email",
            "date_text",
            "time_text",
        ):
            value = extracted.get(field)

            if value is not None:
                state[field] = value

        # A user can correct information after seeing the summary.
        if any(
            extracted.get(field) is not None
            for field in (
                "candidate_name",
                "candidate_email",
                "date_text",
                "time_text",
            )
        ):
            state["status"] = "collecting"
            state["scheduled_at"] = None

        # Combine date and time when both are available.
        if state.get("date_text") and state.get("time_text"):
            try:
                state["scheduled_at"] = self.llm_service.normalize_booking_datetime(
                    date_text=state["date_text"],
                    time_text=state["time_text"],
                )
            except ValueError as exc:
                state["status"] = "collecting"
                self.memory_service.save_booking_state(
                    conversation_id,
                    state,
                )
                return {
                    "type": "booking_incomplete",
                    "message": str(exc),
                }

        # Validate all required information.
        try:
            booking_data = self._validate_booking_details(state)
        except ValueError as exc:
            state["status"] = "collecting"
            self.memory_service.save_booking_state(
                conversation_id,
                state,
            )
            return {
                "type": "booking_incomplete",
                "message": str(exc),
            }

        # All information is available. Ask for confirmation.
        state["status"] = "awaiting_confirmation"

        self.memory_service.save_booking_state(
            conversation_id,
            state,
        )

        return {
            "type": "booking_confirmation_required",
            "message": (
                "Please review your interview booking:\n"
                f"Name: {booking_data.candidate_name}\n"
                f"Email: {booking_data.candidate_email}\n"
                f"Date and time: {booking_data.scheduled_at.isoformat()}\n\n"
                "Reply 'confirm' to save this booking or "
                "'cancel' to cancel it. You can also provide corrections."
            ),
        }

    def _confirm_booking(
        self,
        db: Session,
        conversation_id: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:

        # Validate again immediately before persistence.
        booking_data = self._validate_booking_details(state)

        booking = self.booking_service.create_booking(
            db=db,
            candidate_name=booking_data.candidate_name,
            candidate_email=str(booking_data.candidate_email),
            scheduled_at=booking_data.scheduled_at,
        )

        self.memory_service.clear_booking_state(conversation_id)

        return {
            "type": "booking_confirmed",
            "message": "Your interview has been successfully booked.",
            "booking_id": str(booking.id),
            "scheduled_at": booking.scheduled_at.isoformat(),
        }

    @staticmethod
    def _validate_booking_details(
        state: dict[str, Any],
    ) -> BookingCreate:

        if not state.get("candidate_name"):
            raise ValueError("Please provide your full name.")

        if not state.get("candidate_email"):
            raise ValueError("Please provide your email address.")

        if not state.get("scheduled_at"):
            if not state.get("date_text"):
                raise ValueError("Please provide your preferred interview date.")

            if not state.get("time_text"):
                raise ValueError("Please provide your preferred interview time.")

            raise ValueError("Please provide a clear interview date and time.")

        try:
            scheduled_at = datetime.fromisoformat(
                state["scheduled_at"].replace("Z", "+00:00")
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(
                "The interview date and time are invalid. Please provide them again."
            ) from exc

        if scheduled_at.tzinfo is None or scheduled_at.utcoffset() is None:
            raise ValueError("The interview time must include a timezone.")

        state["scheduled_at"] = scheduled_at.isoformat()

        return BookingCreate(
            candidate_name=state["candidate_name"],
            candidate_email=state["candidate_email"],
            scheduled_at=scheduled_at,
        )

    @staticmethod
    def _is_confirmation(message: str) -> bool:
        return message.strip().lower() in {
            "confirm",
            "yes",
            "yes, confirm",
            "confirm booking",
            "book it",
        }

    @staticmethod
    def _is_cancellation(message: str) -> bool:
        return message.strip().lower() in {
            "cancel",
            "cancel booking",
            "cancel interview",
            "no, cancel",
        }
