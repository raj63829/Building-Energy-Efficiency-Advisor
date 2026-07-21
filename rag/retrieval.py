"""
retrieval.py
------------
High-level convenience wrapper: given a raw user query string, returns
the top-k most relevant document chunks. Loads the persisted TF-IDF
vectorizer + FAISS index once and reuses them (important for the
Streamlit dashboard, which should not rebuild the index on every query).
"""

import os
from rag.embeddings import EmbeddingModel
from rag import vectordb


class Retriever:
    def __init__(self):
        self.embedder = EmbeddingModel().load()
        self.index, self.chunks = vectordb.load_index()

    def retrieve(self, query, top_k=5):
        q_vec = self.embedder.encode([query])
        return vectordb.search(self.index, self.chunks, q_vec, top_k=top_k)


if __name__ == "__main__":
    r = Retriever()
    for res in r.retrieve("What is the recommended AC temperature setpoint?"):
        print(f"[{res['score']:.3f}] {res['source']}: {res['text'][:100]}")
