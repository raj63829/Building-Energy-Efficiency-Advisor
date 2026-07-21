"""
chunking.py
-----------
Splits document text into overlapping word-based chunks suitable for
embedding + retrieval. Overlap preserves context across chunk boundaries
so a fact split across a boundary is not lost to the retriever.
"""

CHUNK_SIZE = 90       # words per chunk
CHUNK_OVERLAP = 20    # words shared between consecutive chunks


def chunk_text(text, source, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        if chunk_words:
            chunks.append({
                "source": source,
                "chunk_id": f"{source}_{chunk_id}",
                "text": " ".join(chunk_words),
            })
            chunk_id += 1
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def chunk_documents(documents):
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc["text"], doc["source"]))
    return all_chunks


if __name__ == "__main__":
    from loader import load_documents
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"Total chunks: {len(chunks)}")
    print(chunks[0])
