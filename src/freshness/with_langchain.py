"""The same search built with LangChain on the same Qdrant collection, to compare it with the plain code."""

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings, SparseVector
from qdrant_client import models

from .search import DEPTH, NEWEST, SHOWN, Encoder, Index, neutral, valid_on


class Dense(Embeddings):
    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.passages(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encoder.question(text)[0]


class Sparse(SparseEmbeddings):
    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [vector(s) for s in self.encoder.sparse.embed(texts)]

    def embed_query(self, text: str) -> SparseVector:
        return vector(self.encoder.question(text)[1])


def vector(sparse) -> SparseVector:
    return SparseVector(indices=list(sparse.indices), values=list(sparse.values))


def store(index: Index) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=index.client,
        collection_name=index.name,
        embedding=Dense(index.encoder),
        sparse_embedding=Sparse(index.encoder),
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="bm25",
        validate_embeddings=False,
    )


def search(built: QdrantVectorStore, arrangement: str, text: str, day: str) -> list[str]:
    """The ids of the passages shown, best first."""
    where = {"plain": None, "newest": NEWEST, "as_of": valid_on(day)}[arrangement]
    exact = models.SearchParams(exact=True)
    found = built.similarity_search_with_score(text, k=DEPTH, filter=where, search_params=exact)
    found.sort(key=lambda pair: (-pair[1], neutral(pair[0].metadata["id"])))
    return [document.metadata["id"] for document, _ in found[:SHOWN]]
