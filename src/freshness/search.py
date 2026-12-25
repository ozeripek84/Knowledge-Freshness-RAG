"""The index in Qdrant and five ways to search it. All get the same passages, vectors and result size.

plain     hybrid search over every version (the baseline)
newest    the same search with a filter: only passages that no later version has replaced
recency   the same search, and a bonus for young passages that halves with every half-life
as_of     the same search with a filter: only passages that were valid on the day the question is about
as_of_reranked   as_of, and a cross-encoder sorts the first candidates again
"""

import hashlib
import os
import time
from dataclasses import dataclass

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from .data import CACHE, FOREVER, Passage

DEPTH = 50  # candidates of each of the two searches
RERANKED = 20
SHOWN = 5  # passages that a reader or a language model gets
THREADS = 2
PREFIX = "Represent this sentence for searching relevant passages: "  # from the model card of bge
ARRANGEMENTS = ("plain", "newest", "recency", "as_of", "as_of_reranked")

# Small int8 models that run on a laptop.
TextEmbedding.add_custom_model(
    model="bge",
    pooling=PoolingType.CLS,
    normalization=True,
    sources=ModelSource(hf="Xenova/bge-small-en-v1.5"),
    dim=384,
    model_file="onnx/model_quantized.onnx",
)
TextCrossEncoder.add_custom_model(
    model="reranker",
    sources=ModelSource(hf="Xenova/ms-marco-MiniLM-L-6-v2"),
    model_file="onnx/model_quantized.onnx",
)


class Encoder:
    """Texts to vectors. Vectors of passages are kept on disk, because they take minutes."""

    def __init__(self) -> None:
        folder = str(CACHE / "models")
        self.dense = TextEmbedding("bge", cache_dir=folder, threads=THREADS)
        self.sparse = SparseTextEmbedding("Qdrant/bm25", cache_dir=folder, avg_len=60)
        self.asked: dict[str, tuple[list[float], models.SparseVector]] = {}

    def passages(self, texts: list[str]) -> np.ndarray:
        """Kept on disk under their texts, whatever the order, so a shuffled index needs no new vectors."""
        each = sorted(set(texts), key=lambda t: (len(t), t))  # similar lengths together, less padding
        file = CACHE / "vectors" / f"bge-{hashlib.sha256(chr(0).join(each).encode()).hexdigest()[:16]}.npy"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            np.save(file, np.array(list(self.dense.embed(each, batch_size=32)), dtype=np.float32))
        place = {text: i for i, text in enumerate(each)}
        return np.load(file)[[place[t] for t in texts]]

    def question(self, text: str) -> tuple[list[float], models.SparseVector]:
        if text not in self.asked:
            sparse = next(iter(self.sparse.query_embed(text)))
            self.asked[text] = (
                next(iter(self.dense.embed([PREFIX + text]))).tolist(),
                models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
            )
        return self.asked[text]


@dataclass
class Found:
    passages: list[Passage]
    gap: Passage | None = None  # the text that fits best, if no version of it was valid on the day


def neutral(name: str) -> bytes:
    """The order of passages with equal scores, which are common in RRF.

    A Qdrant server shuffles them on every call, so the same question can get another answer. A hash is stable
    and prefers neither old nor new passages."""
    return hashlib.sha256(name.encode()).digest()


def stamp(day: str) -> str:
    return f"{day}T00:00:00Z"


def valid_on(day: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="start", range=models.DatetimeRange(lte=stamp(day))),
            models.FieldCondition(key="end", range=models.DatetimeRange(gt=stamp(day))),
        ]
    )


NEWEST = models.Filter(must=[models.FieldCondition(key="newest", match=models.MatchValue(value=True))])


class Index:
    def __init__(self, name: str, passages: list[Passage], encoder: Encoder, today: str) -> None:
        self.name, self.all, self.encoder, self.today = name, passages, encoder, today
        self.reranker: TextCrossEncoder | None = None
        self.chains: dict[str, list[Passage]] = {}
        for p in passages:
            self.chains.setdefault(p.chain, []).append(p)
        address = os.environ.get("QDRANT_URL")
        self.client = QdrantClient(address, timeout=120) if address else QdrantClient(":memory:")
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(
            name,
            vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if address:  # the in-memory mode has no payload index
            for key in ("start", "end"):
                self.client.create_payload_index(name, key, models.PayloadSchemaType.DATETIME)
            self.client.create_payload_index(name, "newest", models.PayloadSchemaType.BOOL)
        texts = [f"{p.title}\n{p.text}" for p in passages]
        dense, sparse = encoder.passages(texts), list(encoder.sparse.embed(texts))
        size = dense.nbytes + sum(8 * len(s.indices) for s in sparse) + sum(len(t.encode()) for t in texts)
        self.megabytes = round(size / 1e6, 2)  # vectors and texts, without the overhead of the database
        points = [
            models.PointStruct(
                id=i,
                vector={
                    "dense": vector.tolist(),
                    "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
                },
                payload={
                    "page_content": p.text,
                    "metadata": {"id": p.id, "title": p.title},
                    "start": stamp(p.start),
                    "end": stamp(p.end),
                    "newest": p.end == FOREVER,
                },
            )
            for i, (p, vector, s) in enumerate(zip(passages, dense, sparse, strict=True))
        ]
        for i in range(0, len(points), 512):
            self.client.upsert(name, points[i : i + 512], wait=True)
        while self.client.get_collection(name).status != models.CollectionStatus.GREEN:
            time.sleep(0.2)  # a server still rearranges the points, and with them the order of equal scores

    def query(self, **options) -> list[models.ScoredPoint]:
        points = self.client.query_points(self.name, with_payload=False, **options).points
        return sorted(points, key=lambda p: (-p.score, neutral(self.all[p.id].id)))

    def hybrid(self, text: str, where: models.Filter | None = None) -> list[models.ScoredPoint]:
        """Vector search and BM25, joined by the ranks of their results (Qdrant's RRF)."""
        return self.query(
            prefetch=self.searches(text, where),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=DEPTH,
        )

    def searches(self, text: str, where: models.Filter | None) -> list[models.Prefetch]:
        dense, sparse = self.encoder.question(text)
        exact = models.SearchParams(exact=True)
        return [
            models.Prefetch(query=dense, using="dense", filter=where, limit=DEPTH, params=exact),
            models.Prefetch(query=sparse, using="bm25", filter=where, limit=DEPTH),
        ]

    def recency(self, text: str, weight: float, half_life: int) -> list[models.ScoredPoint]:
        """score + weight * 0.5 ** (age / half_life), computed inside Qdrant."""
        age = models.DecayParamsExpression(
            x=models.DatetimeKeyExpression(datetime_key="start"),
            target=models.DatetimeExpression(datetime=stamp(self.today)),
            scale=86400 * half_life,
            midpoint=0.5,
        )
        bonus = models.MultExpression(mult=[weight, models.ExpDecayExpression(exp_decay=age)])
        return self.query(
            prefetch=models.Prefetch(
                prefetch=self.searches(text, None),
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=2 * DEPTH,
            ),
            query=models.FormulaQuery(formula=models.SumExpression(sum=["$score", bonus])),
            limit=DEPTH,
        )

    def nearest(self, text: str) -> models.ScoredPoint:
        dense, _ = self.encoder.question(text)
        exact = models.SearchParams(exact=True)
        return self.query(query=dense, using="dense", limit=1, search_params=exact)[0]

    def rerank(self, text: str, points: list[models.ScoredPoint]) -> list[int]:
        if self.reranker is None:
            self.reranker = TextCrossEncoder("reranker", cache_dir=str(CACHE / "models"), threads=THREADS)
        rows = [p.id for p in points[:RERANKED]]
        texts = [f"{self.all[i].title}\n{self.all[i].text}" for i in rows]
        scores = list(self.reranker.rerank(text, texts, batch_size=8))
        return [rows[i] for i in np.argsort([-s for s in scores], kind="stable")] + [
            p.id for p in points[RERANKED:]
        ]

    def search(self, arrangement: str, text: str, day: str | None, weight: float, half_life: int) -> Found:
        """`day` is the day that the question is about, None means today."""
        where = {
            "newest": NEWEST,
            "as_of": valid_on(day or self.today),
            "as_of_reranked": valid_on(day or self.today),
        }.get(arrangement)
        if arrangement == "recency":
            points = self.recency(text, weight, half_life)
        else:
            points = self.hybrid(text, where)
        rows = [p.id for p in points]
        if arrangement == "as_of_reranked":
            rows = self.rerank(text, points)
        found = Found([self.all[i] for i in rows[:SHOWN]])
        if arrangement.startswith("as_of"):
            closest = self.all[self.nearest(text).id]
            if not any(p.valid(day or self.today) for p in self.chains[closest.chain]):
                found.gap = closest
        return found
