import math
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import faiss
    import numpy as np

    FAISS_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    faiss = None
    np = None
    FAISS_AVAILABLE = False


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> Optional[float]:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return None
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return None
    return dot / (norm_a * norm_b)


class InMemoryVectorStore:
    def __init__(self, embedder: Callable[[List[str]], List[List[float]]], index_path: Optional[str] = None):
        self.embedder = embedder
        self.index_path = Path(index_path) if index_path else None
        self.documents: List[Dict[str, Any]] = []
        self._index = None
        self._dimension: Optional[int] = None
        if self.index_path:
            self.load()

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        existing_ids = {doc.get("id") for doc in self.documents if doc.get("id")}
        new_documents = [doc for doc in documents if not doc.get("id") or doc.get("id") not in existing_ids]
        if not new_documents:
            return
        texts = [doc["text"] for doc in new_documents]
        vectors = self.embedder(texts)
        for doc, vector in zip(new_documents, vectors):
            self.documents.append({
                "id": doc.get("id"),
                "text": doc.get("text",""),
                "metadata": doc.get("metadata", {}),
                "vector": vector,
            })
        self._rebuild_faiss_index()
        self.save()

    def query(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.documents:
            return []
        query_vector = self.embedder([query_text])[0]
        if self._index is not None:
            return self._query_faiss(query_vector, top_k)
        scored: List[Dict[str, Any]] = []
        for doc in self.documents:
            score = _cosine_similarity(query_vector, doc["vector"])
            if score is not None:
                scored.append({"score": score, **doc})
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]

    def backend_name(self) -> str:
        return "faiss" if self._index is not None else "python"

    def save(self) -> None:
        if not self.index_path:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        docs_path = self.index_path.with_suffix(".docs.json")
        docs_path.write_text(json.dumps(self.documents, ensure_ascii=False), encoding="utf-8")
        if FAISS_AVAILABLE and self._index is not None:
            faiss.write_index(self._index, str(self.index_path))

    def load(self) -> None:
        if not self.index_path:
            return
        docs_path = self.index_path.with_suffix(".docs.json")
        if docs_path.exists():
            self.documents = json.loads(docs_path.read_text(encoding="utf-8"))
            vectors = [doc.get("vector") for doc in self.documents if doc.get("vector")]
            self._dimension = len(vectors[0]) if vectors else None
        if FAISS_AVAILABLE and self.index_path.exists():
            self._index = faiss.read_index(str(self.index_path))
        elif self.documents:
            self._rebuild_faiss_index()

    def _rebuild_faiss_index(self) -> None:
        if not FAISS_AVAILABLE or not self.documents:
            self._index = None
            return

        vectors = [doc["vector"] for doc in self.documents if doc.get("vector")]
        if not vectors:
            self._index = None
            return

        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            self._index = None
            return

        matrix = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)
        self._dimension = dimension
        self._index = index

    def _query_faiss(self, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
        if not query_vector or len(query_vector) != self._dimension:
            return []

        query = np.asarray([query_vector], dtype="float32")
        faiss.normalize_L2(query)
        scores, indices = self._index.search(query, min(top_k, len(self.documents)))

        hits: List[Dict[str, Any]] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            hits.append({"score": float(score), **self.documents[int(index)]})
        return hits
