import json
from typing import Any

from document_intelligence.db.redis import redis_client


class MemoryService:
    def __init__(
        self,
        max_messages: int = 10,
        expiration_seconds: int = 86400,
    ) -> None:
        self.client = redis_client
        self.max_messages = max_messages
        self.expiration_seconds = expiration_seconds

    def get_history(self, conversation_id: str) -> list[dict[str, str]]:
        key = f"chat:{conversation_id}"

        messages = self.client.lrange(key, 0, -1)

        return [json.loads(message) for message in messages]

    def add_exchange(
        self,
        conversation_id: str,
        question: str,
        answer: str,
    ) -> None:
        key = f"chat:{conversation_id}"

        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]

        serialized_messages = [json.dumps(message) for message in messages]

        self.client.rpush(key, *serialized_messages)
        self.client.ltrim(key, -self.max_messages, -1)
        self.client.expire(key, self.expiration_seconds)

    def clear_history(self, conversation_id: str) -> None:
        key = f"chat:{conversation_id}"
        self.client.delete(key)

    def get_booking_state(self, conversation_id: str) -> dict[str, Any] | None:
        key = f"booking:{conversation_id}"
        state = self.client.get(key)

        if state is None:
            return None

        return json.loads(state)

    def save_booking_state(
        self,
        conversation_id: str,
        state: dict[str, Any],
    ) -> None:
        key = f"booking:{conversation_id}"

        self.client.setex(
            key,
            self.expiration_seconds,
            json.dumps(state),
        )

    def clear_booking_state(self, conversation_id: str) -> None:
        key = f"booking:{conversation_id}"
        self.client.delete(key)
