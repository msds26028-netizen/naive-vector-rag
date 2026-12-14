"""Naive (vanilla) vector RAG.

Pipeline:  load -> chunk -> embed -> index -> retrieve (cosine) -> generate
Embeddings are LSA vectors (TF-IDF followed by truncated SVD), a classic dense
semantic embedding that runs fully offline.
"""
import argparse
import glob
import os
import pickle

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from generator import generate

INDEX_FILE = "index.pkl"


# 1. Document processing -------------------------------------------------------
def load_documents(folder):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.md"))):
        with open(path, encoding="utf-8") as f:
            docs.append({"source": os.path.basename(path), "text": f.read()})
    return docs


def chunk_document(doc, size=2, overlap=1):
    """Split a document into chunks of `size` sentences/lines with `overlap`."""
    lines = [l.strip() for l in doc["text"].splitlines() if l.strip() and not l.startswith("#")]
    title = next((l[2:] for l in doc["text"].splitlines() if l.startswith("# ")), "")
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, len(lines), step):
        part = lines[i:i + size]
        if part:
            chunks.append({"source": doc["source"], "title": title, "text": f"{title}: " + " ".join(part)})
        if i + size >= len(lines):
            break
    return chunks


# 2. Indexing --------------------------------------------------------------------
class VectorIndex:
    def __init__(self, dims=64):
        self.dims = dims

    def build(self, chunks):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        X = self.tfidf.fit_transform(texts)
        k = min(self.dims, X.shape[1] - 1, len(texts) - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        self.vectors = self._normalise(self.svd.fit_transform(X))
        return self

    @staticmethod
    def _normalise(v):
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)

    def embed(self, text):
        return self._normalise(self.svd.transform(self.tfidf.transform([text])))[0]

    # 3. Retrieval -------------------------------------------------------------
    def search(self, query, k=3):
        scores = self.vectors @ self.embed(query)  # cosine similarity
        top = np.argsort(-scores)[:k]
        return [dict(self.chunks[i], score=float(scores[i])) for i in top]

    def save(self, path=INDEX_FILE):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=INDEX_FILE):
        with open(path, "rb") as f:
            return pickle.load(f)


def build_index(folder="data"):
    chunks = [c for d in load_documents(folder) for c in chunk_document(d)]
    index = VectorIndex().build(chunks)
    index.save()
    print(f"Indexed {len(chunks)} chunks from {folder}/")
    return index


# 4. Generation ------------------------------------------------------------------
def answer(index, question, k=3, show=True):
    hits = index.search(question, k)
    if show:
        print("\nRetrieved chunks:")
        for h in hits:
            print(f"  {h['score']:.3f}  [{h['source']}] {h['text'][:90]}...")
    return generate(question, hits), hits


def main():
    p = argparse.ArgumentParser(description="Naive vector RAG")
    p.add_argument("question", nargs="*", help="question to ask (omit for interactive mode)")
    p.add_argument("--rebuild", action="store_true", help="rebuild the index")
    p.add_argument("-k", type=int, default=3, help="number of chunks to retrieve")
    a = p.parse_args()
    index = build_index() if a.rebuild or not os.path.exists(INDEX_FILE) else VectorIndex.load()
    questions = [" ".join(a.question)] if a.question else iter(lambda: input("\nQuestion (blank to quit): "), "")
    for q in questions:
        text, _ = answer(index, q, a.k)
        print("\nAnswer:", text)


if __name__ == "__main__":
    main()
