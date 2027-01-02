"""Sentence embeddings, hybrid retrieval, and SQL-backed vector persistence."""
import hashlib
import logging
import os
import re
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import or_

from .db import Chunk, PolicyDocument, Session

logger = logging.getLogger(__name__)
MODE = os.getenv("EMBEDDINGS", "huggingface")  # "hash" = offline keyword demo mode
THRESHOLD = 0.15 if MODE == "hash" else 0.50  # semantic-only matches need stronger evidence
STOP = set("a an and are be can for from have how i in is it my of on or the to was we what with you your".split())
DEFAULT_TOP_K = max(1, min(20, int(os.getenv("RAG_TOP_K", "3"))))
MIN_RELEVANCE_SCORE = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.35"))
if not 0 <= MIN_RELEVANCE_SCORE <= 1:
    raise ValueError("RAG_MIN_RELEVANCE_SCORE must be between 0 and 1")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.I)

@lru_cache
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        raise ValueError("At least one text chunk is required for embedding")
    if MODE != "hash":
        vectors = model().encode(texts, normalize_embeddings=True).astype("float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError("Embedding model returned an invalid vector shape")
        if not np.isfinite(vectors).all():
            raise RuntimeError("Embedding model returned non-finite vector values")
        return vectors
    out = np.zeros((len(texts), 512), dtype="float32")
    for row, text in zip(out, texts):
        for word in set(re.findall(r"[a-z]+", text.lower())) - STOP:
            row[int(hashlib.md5(word.rstrip("s").encode()).hexdigest(), 16) % 512] = 1
    faiss.normalize_L2(out)
    return out

def add_document(
    name: str,
    text: str,
    document_id: int | None = None,
    pages: list[tuple[int, str]] | None = None,
) -> int:
    if not text.strip() and pages is None:
        raise ValueError("Document contains no extractable text")
    if pages is not None and not any(page_text.strip() for _, page_text in pages):
        raise ValueError("Document contains no extractable text")
    normalized_text = unicodedata.normalize("NFKC", text)
    normalized_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", normalized_text)
    normalized_text = "\n".join(
        " ".join(line.split())
        for line in normalized_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ).strip()
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    if pages is None:
        page_parts = [(part, None) for part in splitter.split_text(normalized_text)]
    else:
        page_parts = [
            (part, page_number)
            for page_number, page_text in pages
            for part in splitter.split_text(
                "\n".join(
                    " ".join(line.split())
                    for line in unicodedata.normalize("NFKC", page_text)
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                    .split("\n")
                ).strip()
            )
        ]
    if not page_parts:
        raise ValueError("Document contains no extractable text")
    logger.info(
        "rag_stage document_id=%s stage=chunking timestamp=%s chunks=%s",
        document_id,
        datetime.now(timezone.utc).isoformat(),
        len(page_parts),
    )
    vectors = embed([part for part, _ in page_parts])
    model_name = (
        "hash-token-v1"
        if MODE == "hash"
        else "sentence-transformers/all-MiniLM-L6-v2"
    )
    dimension = int(vectors.shape[1])
    logger.info(
        "rag_stage document_id=%s stage=embedding_complete chunks=%s dimension=%s model=%s",
        document_id,
        len(page_parts),
        dimension,
        model_name,
    )
    with Session.begin() as session:
        if document_id is None:
            session.query(Chunk).filter_by(document=name).delete()
        else:
            session.query(Chunk).filter_by(policy_document_id=document_id).delete()
        session.add_all(
            Chunk(
                document=name,
                policy_document_id=document_id,
                page_number=page_number,
                chunk_index=chunk_index,
                embedding_model=model_name,
                embedding_dimension=dimension,
                text=part,
                vector=vector.tobytes(),
            )
            for chunk_index, ((part, page_number), vector) in enumerate(zip(page_parts, vectors))
        )
    logger.info("rag_stage document_id=%s stage=chunks_persisted count=%s", document_id, len(page_parts))
    return len(page_parts)

def _tokens(text: str) -> set[str]:
    return {
        token.rstrip("s")
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) > 2 and token not in STOP
    }


def search(
    query: str,
    k: int | None = None,
    document: str | None = None,
) -> list[dict]:
    top_k = DEFAULT_TOP_K if k is None else max(1, min(20, k))
    with Session() as s:
        rows = s.query(Chunk).outerjoin(
            PolicyDocument, Chunk.policy_document_id == PolicyDocument.id
        ).filter(
            or_(
                Chunk.policy_document_id.is_(None),
                (
                    (PolicyDocument.status == "active")
                    & (PolicyDocument.processing_status == "completed")
                ),
            )
        )
        if document:
            rows = rows.filter(Chunk.document == document)
        chunks = rows.order_by(Chunk.id.asc()).all()
    if not chunks:
        logger.info("rag_search stage=load_chunks count=0")
        return []

    query_vector = embed([query])
    query_dimension = query_vector.shape[1]
    compatible = []
    compatible_indexes = []
    for chunk_index, chunk in enumerate(chunks):
        vector = np.frombuffer(chunk.vector, dtype="float32")
        if vector.size == query_dimension and np.isfinite(vector).all():
            compatible.append(vector)
            compatible_indexes.append(chunk_index)
        else:
            logger.warning(
                "rag_search skipped_incompatible_vector chunk_id=%s stored_dimension=%s query_dimension=%s",
                chunk.id,
                vector.size,
                query_dimension,
            )

    semantic_scores: dict[int, float] = {}
    if compatible:
        vectors = np.stack(compatible).astype("float32")
        index = faiss.IndexFlatIP(query_dimension)
        index.add(vectors)
        scores, ids = index.search(query_vector, len(compatible))
        semantic_scores = {
            compatible_indexes[int(index_id)]: float(score)
            for score, index_id in zip(scores[0], ids[0])
            if index_id >= 0
        }
    logger.info(
        "rag_search stage=faiss_index_rebuilt chunks=%s compatible=%s dimension=%s",
        len(chunks),
        len(compatible),
        query_dimension,
    )

    query_tokens = _tokens(query)
    ranked = []
    seen_chunks: set[tuple[str, int | None, str]] = set()
    for chunk_index, chunk in enumerate(chunks):
        dedupe_key = (chunk.document, chunk.page_number, " ".join(chunk.text.casefold().split()))
        if dedupe_key in seen_chunks:
            continue
        seen_chunks.add(dedupe_key)
        semantic = semantic_scores.get(chunk_index, 0.0)
        chunk_tokens = _tokens(chunk.text)
        lexical = len(query_tokens & chunk_tokens) / max(1, len(query_tokens))
        if semantic < THRESHOLD and lexical < 0.20:
            continue
        relevance = 0.75 * max(0.0, semantic) + 0.25 * lexical
        if relevance < MIN_RELEVANCE_SCORE:
            continue
        method = "hybrid" if semantic >= THRESHOLD and lexical > 0 else (
            "semantic" if semantic >= THRESHOLD else "keyword"
        )
        ranked.append({
            "chunk_id": chunk.id,
            "document": chunk.document,
            "page_number": chunk.page_number,
            "text": chunk.text,
            "similarity": round(semantic, 3),
            "keyword_score": round(lexical, 3),
            "relevance_score": round(relevance, 3),
            "retrieval_method": method,
        })
    ranked.sort(key=lambda result: (result["relevance_score"], result["similarity"]), reverse=True)
    results = ranked[:top_k]
    logger.info(
        "rag_search stage=complete returned=%s candidates=%s",
        len(results),
        len(ranked),
    )
    return results
