import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from groq import Groq

from document_intelligence.core.config import settings


class LLMService:
    def __init__(self) -> None:
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model

    def generate_response(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        if not messages:
            raise ValueError("Messages cannot be empty.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )

            answer = response.choices[0].message.content

            if not answer:
                raise RuntimeError("The LLM returned an empty response.")

            return answer.strip()

        except Exception as exc:
            raise RuntimeError(
                f"Failed to generate response using Groq: {exc}"
            ) from exc

    def analyze_booking_message(
        self,
        message: str,
        booking_active: bool = False,
        existing_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        existing_state = existing_state or {}

        system_prompt = """
You are an interview booking intent classifier and information extractor.

Return ONLY a valid JSON object with exactly these fields:

{
    "intent": "booking" or "other",
    "candidate_name": null,
    "candidate_email": null,
    "date_text": null,
    "time_text": null
}

Rules:

1. If no booking is active, classify as "booking" only when the
   user explicitly wants to schedule an interview.
   Questions about interview procedures or policies are "other".

2. If a booking is active, classify as "booking".

3. Extract only details supported by the latest user message.
   Do not invent candidate details.

4. Extract date and time independently.
   For example, "December 10" is a date, and "10 AM" is a time.

5. Use the existing booking state to understand corrections and
   references, but do not return old values as newly extracted values.

6. A correction should return the corrected field.

7. Do not interpret "yes" or "confirm" as a name, email, date, or time.

8. Return null for fields not supplied in the latest message.

9. Return valid JSON only. No Markdown or explanations.
"""

        user_prompt = (
            f"Booking active: {booking_active}\n"
            f"Existing booking details: {json.dumps(existing_state)}\n"
            f"Latest user message: {message}"
        )

        response = self.generate_response(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )

        try:
            result = json.loads(response)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "The LLM returned invalid booking extraction JSON."
            ) from exc

        required_fields = {
            "intent",
            "candidate_name",
            "candidate_email",
            "date_text",
            "time_text",
        }

        if not isinstance(result, dict) or not required_fields.issubset(result):
            raise RuntimeError("The LLM returned an invalid booking structure.")

        if result["intent"] not in {"booking", "other"}:
            raise RuntimeError("Invalid booking intent returned by LLM.")

        return result

    def normalize_booking_datetime(
        self,
        date_text: str,
        time_text: str,
    ) -> str:
        timezone = ZoneInfo("Asia/Kathmandu")
        current_time = datetime.now(timezone)

        messages = [
            {
                "role": "system",
                "content": (
                    "Convert the supplied interview date and time into "
                    "an ISO 8601 datetime with the Asia/Kathmandu timezone. "
                    "The current local date and time are provided. "
                    "If the date is ambiguous or invalid, return exactly "
                    "INVALID. Do not invent a date. If the year is omitted, "
                    "choose the next future occurrence of that date. "
                    "Return only the ISO 8601 datetime or INVALID."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current local time: {current_time.isoformat()}\n"
                    f"Date: {date_text}\n"
                    f"Time: {time_text}"
                ),
            },
        ]

        result = self.generate_response(messages, temperature=0.0)

        if result == "INVALID":
            raise ValueError(
                "I couldn't understand that date and time. Please provide them again."
            )

        try:
            parsed = datetime.fromisoformat(result)
        except ValueError as exc:
            raise ValueError("The date and time could not be interpreted.") from exc

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("The interpreted date and time lack a timezone.")

        return parsed.isoformat()
