from typing import Literal

import tiktoken


ChunkingStrategy = Literal["fixed_size", "recursive"]


class ChunkingService:
    """Split extracted document text into smaller chunks."""

    def __init__(self) -> None:
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def chunk_text(
        self,
        text: str,
        strategy: ChunkingStrategy,
        chunk_size: int = 200,
        overlap: int = 30,
    ) -> list[str]:
        if not text.strip():
            raise ValueError("Cannot chunk empty text.")

        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        if strategy == "fixed_size":
            return self._fixed_size(text, chunk_size, overlap)

        if strategy == "recursive":
            return self._recursive(text, chunk_size)

        raise ValueError(f"Unsupported chunking strategy: {strategy}")

    def _fixed_size(
        self,
        text: str,
        chunk_size: int,
        overlap: int,
    ) -> list[str]:
        tokens = self.encoding.encode(text)
        step = chunk_size - overlap

        chunks = [
            self.encoding.decode(tokens[start : start + chunk_size])
            for start in range(0, len(tokens), step)
        ]

        return [chunk for chunk in chunks if chunk.strip()]

    def _recursive(
        self,
        text: str,
        chunk_size: int,
    ) -> list[str]:
        separators = ["\n\n", "\n", ". ", " "]

        fragments = self._split_recursively(
            text,
            separators,
            chunk_size,
        )

        return self._merge_fragments(fragments, chunk_size)

    def _split_recursively(
        self,
        text: str,
        separators: list[str],
        chunk_size: int,
    ) -> list[str]:
        if len(self.encoding.encode(text)) <= chunk_size:
            return [text] if text.strip() else []

        if not separators:
            return self._fixed_size(text, chunk_size, 0)

        separator = separators[0]

        if separator not in text:
            return self._split_recursively(
                text,
                separators[1:],
                chunk_size,
            )

        parts = text.split(separator)

        fragments = [
            part + separator
            for part in parts[:-1]
        ]
        fragments.append(parts[-1])

        result: list[str] = []

        for fragment in fragments:
            result.extend(
                self._split_recursively(
                    fragment,
                    separators[1:],
                    chunk_size,
                )
            )

        return result

    def _merge_fragments(
        self,
        fragments: list[str],
        chunk_size: int,
    ) -> list[str]:
        chunks: list[str] = []
        current = ""

        for fragment in fragments:
            candidate = current + fragment

            if len(self.encoding.encode(candidate)) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())

                current = fragment

        if current.strip():
            chunks.append(current.strip())

        return chunks
