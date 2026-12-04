from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.orm import Session

from document_intelligence.models.booking import Booking
from document_intelligence.repositories.booking_repository import (
    BookingRepository,
)


class BookingService:
    def __init__(
        self,
        booking_repository: BookingRepository,
    ) -> None:
        self.booking_repository = booking_repository

    def create_booking(
        self,
        db: Session,
        candidate_name: str,
        candidate_email: str,
        scheduled_at: datetime,
    ) -> Booking:
        candidate_name = candidate_name.strip()
        candidate_email = candidate_email.strip().lower()

        if not candidate_name:
            raise ValueError("Candidate name cannot be empty.")

        if not candidate_email:
            raise ValueError("Candidate email cannot be empty.")

        if scheduled_at.tzinfo is None or scheduled_at.utcoffset() is None:
            raise ValueError(
                "Interview date and time must include timezone information."
            )

        if scheduled_at <= datetime.now(UTC):
            raise ValueError("Interview date and time must be in the future.")

        booking = Booking(
            candidate_name=candidate_name,
            candidate_email=candidate_email,
            scheduled_at=scheduled_at,
            status="confirmed",
        )

        return self.booking_repository.create(db, booking)

    def get_booking(
        self,
        db: Session,
        booking_id: UUID,
    ) -> Booking | None:
        return self.booking_repository.get_by_id(db, booking_id)
