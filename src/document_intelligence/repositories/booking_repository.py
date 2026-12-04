import uuid

from sqlalchemy.orm import Session

from document_intelligence.models.booking import Booking


class BookingRepository:
    def create(self, db: Session, booking: Booking) -> Booking:
        db.add(booking)
        db.commit()
        db.refresh(booking)
        return booking

    def get_by_id(self, db: Session, booking_id: uuid.UUID) -> Booking | None:
        return db.get(Booking, booking_id)
