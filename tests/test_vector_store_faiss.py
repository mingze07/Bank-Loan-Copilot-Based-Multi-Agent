import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.common.vector_store import FAISS_AVAILABLE, InMemoryVectorStore


def embed_texts(texts):
    vectors = []
    for text in texts:
        vector = [0.0, 0.0, 0.0]
        if "经营" in text:
            vector[0] = 1.0
        if "房产" in text:
            vector[1] = 1.0
        if "教育" in text:
            vector[2] = 1.0
        vectors.append(vector)
    return vectors


def test_vector_store_uses_faiss_when_available():
    store = InMemoryVectorStore(embed_texts)
    store.add_documents([
        {"id": "business", "text": "经营贷适用于企业周转", "metadata": {"source": "policy"}},
        {"id": "mortgage", "text": "房产抵押贷款适合长期资金需求", "metadata": {"source": "policy"}},
        {"id": "education", "text": "教育贷款支持学习培训", "metadata": {"source": "policy"}},
    ])

    hits = store.query("经营周转", top_k=1)

    assert store.backend_name() == ("faiss" if FAISS_AVAILABLE else "python")
    assert hits[0]["id"] == "business"


def test_vector_store_can_persist_and_reload(tmp_path):
    index_path = tmp_path / "knowledge.faiss"
    store = InMemoryVectorStore(embed_texts, index_path=str(index_path))
    store.add_documents([
        {"id": "business", "text": "经营贷适用于企业周转", "metadata": {"source": "policy"}},
        {"id": "mortgage", "text": "房产抵押贷款适合长期资金需求", "metadata": {"source": "policy"}},
    ])

    reloaded = InMemoryVectorStore(embed_texts, index_path=str(index_path))
    reloaded.add_documents([
        {"id": "business", "text": "经营贷适用于企业周转", "metadata": {"source": "policy"}},
    ])
    hits = reloaded.query("经营周转", top_k=1)

    assert len(reloaded.documents) == 2
    assert hits[0]["id"] == "business"
