from functools import lru_cache
from qdrant_client import QdrantClient
from qdrant_client.models import Distance , VectorParams
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

from app.config import settings

@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embidding_model,
        model_kwargs={"device":"cpu"},
        encode_kwargs={"normalise_embeddings":True},
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    return QdrantClient(path=settings.qdrant_path)


def get_vector_store() -> QdrantVectorStore:
    client = get_qdrant_client()
    embeddings = get_embeddings()
    collection = settings.qdrant_collection

    if not client.collection_exists(collection):
        vector_size = len(embeddings.embed_query("dimension probe"))
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    return QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=embeddings,
    )


def add_documents_to_store(chunks: list[Document]) -> int:
    if not chunks:
        return 0
    store = get_vector_store()
    store.add_documents(chunks)
    return len(chunks)