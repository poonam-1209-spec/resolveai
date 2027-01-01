"""Embeddings and FAISS retrieval. Vectors persist in SQL; the index is rebuilt per query."""
import hashlib, os, re
from functools import lru_cache
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .db import Chunk, Session

MODE = os.getenv("EMBEDDINGS", "huggingface")  # "hash" = offline keyword demo mode
THRESHOLD = 0.15 if MODE == "hash" else 0.35  # untuned starting values
STOP = set("a an and are be can for from have how i in is it my of on or the to was we what with you your".split())

@lru_cache
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts: list[str]) -> np.ndarray:
    if MODE != "hash":
        return model().encode(texts, normalize_embeddings=True).astype("float32")
    out = np.zeros((len(texts), 512), dtype="float32")
    for row, text in zip(out, texts):
        for word in set(re.findall(r"[a-z]+", text.lower())) - STOP:
            row[int(hashlib.md5(word.rstrip("s").encode()).hexdigest(), 16) % 512] = 1
    faiss.normalize_L2(out)
    return out

def add_document(name: str, text: str) -> int:
    parts = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80).split_text(text)
    if not parts:
        raise ValueError("Document contains no extractable text")
    with Session.begin() as s:
        s.query(Chunk).filter_by(document=name).delete()
        s.add_all(Chunk(document=name, text=p, vector=v.tobytes()) for p, v in zip(parts, embed(parts)))
    return len(parts)

def search(query: str, k: int = 3) -> list[dict]:
    with Session() as s:
        chunks = s.query(Chunk).all()
    if not chunks:
        return []
    vectors = np.stack([np.frombuffer(c.vector, dtype="float32") for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    scores, ids = index.search(embed([query]), min(k, len(chunks)))
    return [{"document": chunks[i].document, "text": chunks[i].text, "similarity": round(float(v), 3)}
            for v, i in zip(scores[0], ids[0]) if v >= THRESHOLD]
