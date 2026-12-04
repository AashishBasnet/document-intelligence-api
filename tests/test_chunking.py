import pytest

from document_intelligence.services.chunking_service import ChunkingService


@pytest.fixture
def chunking_service() -> ChunkingService:
    return ChunkingService()


# Fixed-size chunking


def test_fixed_size_returns_chunks(
    chunking_service: ChunkingService,
) -> None:
    text = " ".join(["machine learning"] * 100)

    chunks = chunking_service.chunk_text(
        text=text,
        strategy="fixed_size",
        chunk_size=20,
        overlap=5,
    )

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)

    for chunk in chunks:
        assert len(chunking_service.encoding.encode(chunk)) <= 20


def test_fixed_size_applies_overlap(
    chunking_service: ChunkingService,
) -> None:
    text = " ".join(["python programming"] * 50)
    chunk_size = 20
    overlap = 5

    chunks = chunking_service.chunk_text(
        text=text,
        strategy="fixed_size",
        chunk_size=chunk_size,
        overlap=overlap,
    )

    tokens = chunking_service.encoding.encode(text)
    first_chunk_tokens = chunking_service.encoding.encode(chunks[0])
    second_chunk_tokens = chunking_service.encoding.encode(chunks[1])

    expected_second_start = chunk_size - overlap

    assert first_chunk_tokens == tokens[:chunk_size]
    assert (
        second_chunk_tokens
        == tokens[expected_second_start : expected_second_start + chunk_size]
    )


def test_fixed_size_short_text_returns_one_chunk(
    chunking_service: ChunkingService,
) -> None:
    text = "Python is a programming language."

    chunks = chunking_service.chunk_text(
        text=text,
        strategy="fixed_size",
        chunk_size=100,
        overlap=10,
    )

    assert len(chunks) == 1
    assert chunks[0] == text


# Recursive chunking


def test_recursive_returns_multiple_chunks(
    chunking_service: ChunkingService,
) -> None:
    text = (
        "Machine learning is a branch of artificial intelligence.\n\n"
        "Python is commonly used for machine learning applications.\n\n"
        "Vector databases store numerical representations called embeddings."
    )

    chunks = chunking_service.chunk_text(
        text=text,
        strategy="recursive",
        chunk_size=12,
        overlap=0,
    )

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)

    for chunk in chunks:
        assert len(chunking_service.encoding.encode(chunk)) <= 12


def test_recursive_short_text_returns_one_chunk(
    chunking_service: ChunkingService,
) -> None:
    text = "RAG combines retrieval with generation."

    chunks = chunking_service.chunk_text(
        text=text,
        strategy="recursive",
        chunk_size=100,
    )

    assert len(chunks) == 1
    assert chunks[0] == text


def test_recursive_preserves_document_content(
    chunking_service: ChunkingService,
) -> None:
    text = (
        "Python supports machine learning.\n\n"
        "Qdrant stores vector embeddings.\n\n"
        "Redis stores conversation history."
    )

    chunks = chunking_service.chunk_text(
        text=text,
        strategy="recursive",
        chunk_size=10,
        overlap=0,
    )

    combined_text = " ".join(chunks)

    for word in [
        "Python",
        "machine learning",
        "Qdrant",
        "embeddings",
        "Redis",
        "conversation history",
    ]:
        assert word in combined_text


# Input validation


def test_empty_text_raises_value_error(
    chunking_service: ChunkingService,
) -> None:
    with pytest.raises(ValueError, match="Cannot chunk empty text"):
        chunking_service.chunk_text(
            text="   ",
            strategy="fixed_size",
        )


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_raises_value_error(
    chunking_service: ChunkingService,
    chunk_size: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Chunk size must be greater than zero",
    ):
        chunking_service.chunk_text(
            text="Some sample document text.",
            strategy="fixed_size",
            chunk_size=chunk_size,
        )


@pytest.mark.parametrize("overlap", [-1, 10])
def test_invalid_overlap_raises_value_error(
    chunking_service: ChunkingService,
    overlap: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Overlap must be non-negative and smaller than chunk size",
    ):
        chunking_service.chunk_text(
            text="Some sample document text.",
            strategy="fixed_size",
            chunk_size=10,
            overlap=overlap,
        )


def test_unsupported_strategy_raises_value_error(
    chunking_service: ChunkingService,
) -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported chunking strategy",
    ):
        chunking_service.chunk_text(
            text="Some sample document text.",
            strategy="unsupported",
        )
