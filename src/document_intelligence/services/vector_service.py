from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models

from document_intelligence.db.qdrant import qdrant_client


class VectorService:
    VECTOR_SIZE = 384

    def __init__(self, collection_name: str = "documents") -> None:
        self.client = qdrant_client
        self.collection_name = collection_name

    def create_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

    def store_embeddings(
        self,
        document_id: str,
        filename: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            raise ValueError("Cannot store an empty list of chunks.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if any(not chunk.strip() for chunk in chunks):
            raise ValueError("Chunks cannot contain empty text.")

        if any(len(vector) != self.VECTOR_SIZE for vector in embeddings):
            raise ValueError(
                f"Every embedding must have {self.VECTOR_SIZE} dimensions."
            )

        points = []

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings, strict=True)
        ):
            point_id = str(
                uuid5(NAMESPACE_URL, f"{document_id}:{index}")
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "document_id": document_id,
                        "filename": filename,
                        "chunk_index": index,
                        "text": chunk,
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search_similar(
        self,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if len(query_embedding) != self.VECTOR_SIZE:
            raise ValueError(
                f"Query embedding must have {self.VECTOR_SIZE} dimensions."
            )

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "id": point.id,
                "score": point.score,
                "document_id": (point.payload or {}).get("document_id"),
                "filename": (point.payload or {}).get("filename"),
                "chunk_index": (point.payload or {}).get("chunk_index"),
                "text": (point.payload or {}).get("text"),
            }
            for point in results.points
        ]

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )