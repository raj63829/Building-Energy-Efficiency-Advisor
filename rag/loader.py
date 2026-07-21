"""
loader.py
---------
Loads raw text out of every PDF in documents/ using pypdf, ready for
chunking. Falls back gracefully with a warning if a PDF is unreadable.
"""

import os
import glob
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_DIR = os.path.join(BASE_DIR, "documents")


def load_documents():
    """Returns a list of dicts: {source, text}"""
    documents = []
    pdf_paths = sorted(glob.glob(os.path.join(DOC_DIR, "*.pdf")))

    for path in pdf_paths:
        try:
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            documents.append({
                "source": os.path.basename(path),
                "text": text,
            })
        except Exception as e:
            print(f"[loader] Warning: failed to read {path}: {e}")

    return documents


if __name__ == "__main__":
    docs = load_documents()
    for d in docs:
        print(f"{d['source']}: {len(d['text'])} characters")
