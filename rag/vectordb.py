"""
vectordb.py
-----------
Builds and queries a FAISS vector index over the embedded document
chunks. Uses inner-product search over L2-normalized vectors, which is
mathematically equivalent to cosine-similarity ranking -- the standard
choice for text retrieval.

Persists:
    models/faiss.index      -> the FAISS index
    models/chunk_store.pkl  -> parallel list of chunk metadata (source, text)
"""

import os
import joblib
import numpy as np
import faiss

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

INDEX_PATH = os.path.join(MODEL_DIR, "faiss.index")
STORE_PATH = os.path.join(MODEL_DIR, "chunk_store.pkl")


def _normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    return vectors / norms


def build_index(vectors, chunks):
    vectors = _normalize(vectors.astype("float32"))
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, INDEX_PATH)
    joblib.dump(chunks, STORE_PATH)
    return index


def load_index():
    index = faiss.read_index(INDEX_PATH)
    chunks = joblib.load(STORE_PATH)
    return index, chunks


def search(index, chunks, query_vector, top_k=5):
    query_vector = _normalize(query_vector.astype("float32"))
    scores, indices = index.search(query_vector, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({**chunks[idx], "score": float(score)})
    return results


if __name__ == "__main__":
    from loader import load_documents
    from chunking import chunk_documents
    from embeddings import EmbeddingModel

    docs = load_documents()
    chunks = chunk_documents(docs)
    texts = [c["text"] for c in chunks]

    embedder = EmbeddingModel()
    embedder.fit(texts)
    vectors = embedder.encode(texts)
    embedder.save()

    index = build_index(vectors, chunks)
    print(f"Built FAISS index with {index.ntotal} vectors, dim={vectors.shape[1]}")

    # quick smoke test
    q_vec = embedder.encode(["How can I reduce HVAC energy after work hours?"])
    results = search(index, chunks, q_vec, top_k=3)
    for r in results:
        print(f"[{r['score']:.3f}] {r['source']}: {r['text'][:80]}...")
