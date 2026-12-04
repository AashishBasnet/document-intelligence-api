from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class BookingCreate(BaseModel):
    candidate_name: str = Field(min_length=1, max_length=150)
    candidate_email: EmailStr
    scheduled_at: datetime


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    candidate_name: str
    candidate_email: EmailStr
    scheduled_at: datetime
    status: str
    created_at: datetime
