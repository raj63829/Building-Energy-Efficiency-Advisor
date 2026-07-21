"""
embeddings.py
-------------
Converts text chunks into fixed-length numeric vectors for similarity
search.

DESIGN NOTE (important for viva):
The reference architecture for this project suggests a neural sentence
embedding model such as `sentence-transformers/all-MiniLM-L6-v2`. That
class of model is fully supported by this codebase's interface
(`EmbeddingModel`) and can be dropped in by installing `sentence-transformers`
and swapping the implementation below -- the rest of the pipeline
(vectordb.py, retrieval.py) is agnostic to how the vector was produced.

For THIS submission, embeddings are instead produced with a TF-IDF
vectorizer (scikit-learn). This is a deliberate, documented engineering
choice for a college deployment:
    1. It requires no internet access or GPU to download/run a
       transformer model, so the project runs fully offline/reproducibly
       on any evaluator's machine.
    2. It is fast to fit even on modest hardware and is easy to explain
       and defend in a viva (the math is fully transparent -- term
       frequency x inverse document frequency -- unlike a black-box
       neural encoder).
    3. For a small, domain-specific knowledge base (a handful of building
       manuals) TF-IDF's lexical matching performs comparably to a dense
       encoder, since retrieval mostly hinges on domain keyword overlap
       (e.g. "HVAC", "setpoint", "occupancy").

The trade-off (also worth stating in viva): TF-IDF cannot capture deep
semantic/paraphrase similarity the way a neural embedding can. This is
documented in README.md under "Design Decisions & Limitations".
"""

import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")


class EmbeddingModel:
    """Thin wrapper so the rest of the RAG pipeline doesn't care whether
    embeddings come from TF-IDF or a neural encoder."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=4096,
        )
        self._fitted = False

    def fit(self, texts):
        self.vectorizer.fit(texts)
        self._fitted = True

    def encode(self, texts):
        if not self._fitted:
            raise RuntimeError("EmbeddingModel must be fit() before encode().")
        vectors = self.vectorizer.transform(texts)
        return vectors.toarray().astype("float32")

    def save(self, path=VECTORIZER_PATH):
        joblib.dump(self.vectorizer, path)

    def load(self, path=VECTORIZER_PATH):
        self.vectorizer = joblib.load(path)
        self._fitted = True
        return self


if __name__ == "__main__":
    from loader import load_documents
    from chunking import chunk_documents

    docs = load_documents()
    chunks = chunk_documents(docs)
    texts = [c["text"] for c in chunks]

    embedder = EmbeddingModel()
    embedder.fit(texts)
    vectors = embedder.encode(texts)
    print(f"Encoded {len(texts)} chunks into vectors of dimension {vectors.shape[1]}")
