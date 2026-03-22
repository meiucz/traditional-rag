from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from pinecone import Pinecone

try:
    from .config import settings
except ImportError:
    from config import settings


class Stats(BaseModel):
    total_vectors: int
    index_name: str


def _get_index():
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return pc.Index(settings.PINECONE_INDEX_NAME)


def get_stats() -> Stats:
    index = _get_index()
    stats = index.describe_index_stats()
    total_vectors = stats.get("total_vector_count", 0)
    return Stats(total_vectors=total_vectors, index_name=settings.PINECONE_INDEX_NAME)


def delete_all() -> None:
    index = _get_index()
    index.delete(delete_all=True)


def delete_by_id(doc_id: str) -> None:
    """
    Delete all vectors belonging to a given document_id.
    Assumes document_id is stored as metadata.
    """
    index = _get_index()
    index.delete(filter={"document_id": {"$eq": doc_id}})


def delete_by_filter(filter_query: Dict[str, Any]) -> None:
    index = _get_index()
    index.delete(filter=filter_query)


def update_metadata(document_id: str, new_metadata: Dict[str, Any]) -> None:
    """
    Update metadata for all chunks of a document.
    This is implemented by fetching IDs via filter and re-upserting.
    """
    index = _get_index()
    stats = index.query(
        vector=[0.0] * settings.get_pinecone_dimension(),  # dummy vector
        top_k=1,
        filter={"document_id": {"$eq": document_id}},
        include_metadata=True,
        include_values=False,
    )
    # In a real implementation, you'd maintain IDs externally.
    # For now, this is a placeholder to illustrate structure.
    # Consider storing and updating metadata at ingestion time instead.
    return
