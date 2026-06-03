"""
Optimized FAISS Vector Store Layer for NeoResearch.

Responsibilities:
- Store embeddings
- Load/save FAISS index
- Retrieve candidate chunks
- Improve recall using query expansion + keyword fallback
- Preserve metadata for citations
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Dict, List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

_vector_store = None
_embeddings = None


STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for",
    "with", "by", "is", "are", "was", "were", "be", "been",
    "being", "this", "that", "these", "those", "it", "as",
    "at", "from", "into", "about", "what", "which", "who",
    "when", "where", "why", "how", "does", "do", "did",
    "can", "could", "should", "would", "may", "might",
    "define", "explain", "role", "difference", "between",
}


def tokenize(text: str) -> List[str]:
    return [
        token.lower()
        for token in re.findall(r"[a-zA-Z0-9]+", text or "")
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

    return _embeddings


def load_vector_store():
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    index_dir = Path(FAISS_INDEX_PATH)
    faiss_file = index_dir / "index.faiss"

    if not faiss_file.exists():
        return None

    try:
        _vector_store = FAISS.load_local(
            str(index_dir),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )

        return _vector_store

    except Exception as exc:
        print(f"[FAISS LOAD ERROR] {exc}")
        return None


def save_vector_store():
    global _vector_store

    if _vector_store is None:
        return

    index_dir = Path(FAISS_INDEX_PATH)
    index_dir.mkdir(parents=True, exist_ok=True)

    _vector_store.save_local(str(index_dir))


def reset_vector_store():
    global _vector_store

    _vector_store = None

    index_dir = Path(FAISS_INDEX_PATH)

    if index_dir.exists():
        shutil.rmtree(index_dir, ignore_errors=True)


def expand_query(query: str) -> List[str]:
    query = query.strip()

    expansions = [query]

    q_lower = query.lower()

    academic_expansions = {
        "four waves": [
            "four waves statistical neural pre-trained large language models",
            "statistical language models neural language models pre-trained language models large language models",
            "language models categorized into four waves",
        ],
        "scaling laws": [
            "scaling laws model size data performance",
            "scaling laws predict large language model performance",
            "scaling laws training billions parameters massive text data",
        ],
        "nlms": [
            "neural language models data sparsity embeddings",
            "early neural language models solve data sparsity",
        ],
        "self-attention": [
            "self-attention transformer attention score words sentence document",
            "transformer architecture self-attention compute attention score",
        ],
        "gpt-1": [
            "GPT-1 GPT-2 difference generative pre-training",
            "GPT-1 GPT-2 decoder-only transformer",
        ],
        "gpt-2": [
            "GPT-2 GPT-1 difference WebText zero-shot",
            "GPT-1 GPT-2 decoder-only transformer",
        ],
    }

    for key, values in academic_expansions.items():
        if key in q_lower:
            expansions.extend(values)

    expansions.extend(
        [
            f"definition of {query}",
            f"explanation of {query}",
            f"{query} in research paper",
        ]
    )

    seen = set()
    unique_expansions = []

    for item in expansions:
        normalized = item.lower().strip()

        if normalized and normalized not in seen:
            unique_expansions.append(item)
            seen.add(normalized)

    return unique_expansions


def add_to_vector_store(
    chunks: List[Dict],
    filename: str,
    replace_existing: bool = False,
):
    global _vector_store

    if replace_existing:
        reset_vector_store()

    load_vector_store()

    texts = []
    metadatas = []

    for idx, chunk in enumerate(chunks):
        text = chunk.get("text", "").strip()

        if not text:
            continue

        texts.append(text)

        metadatas.append(
            {
                "source": filename,
                "page": chunk.get("page", 1),
                "chunk_id": chunk.get("chunk_id", idx),
                "section": chunk.get("section", "Unknown"),
                "document": filename,
            }
        )

    if not texts:
        return

    if _vector_store is None:
        _vector_store = FAISS.from_texts(
            texts=texts,
            embedding=get_embeddings(),
            metadatas=metadatas,
        )

    else:
        _vector_store.add_texts(
            texts=texts,
            metadatas=metadatas,
        )

    save_vector_store()


def _keyword_fallback_search(
    query: str,
    existing_ids: set,
    max_results: int = 5,
) -> List[Dict]:
    store = load_vector_store()

    if store is None:
        return []

    query_tokens = set(tokenize(query))

    if not query_tokens:
        return []

    try:
        doc_dict = getattr(store.docstore, "_dict", {})
        candidates = []

        for doc in doc_dict.values():
            content = doc.page_content or ""
            metadata = doc.metadata or {}

            chunk_id = metadata.get("chunk_id", -1)

            if chunk_id in existing_ids:
                continue

            content_tokens = set(tokenize(content))

            if not content_tokens:
                continue

            overlap = len(query_tokens & content_tokens)
            coverage = overlap / max(len(query_tokens), 1)

            exact_bonus = 0.0
            q_clean = " ".join(tokenize(query))
            c_clean = " ".join(tokenize(content))

            if q_clean and q_clean in c_clean:
                exact_bonus = 0.35

            keyword_score = coverage + exact_bonus

            if keyword_score > 0:
                candidates.append(
                    {
                        "content": content,
                        "metadata": metadata,
                        "score": 1.0 - min(keyword_score, 0.95),
                        "keyword_fallback_score": round(keyword_score, 4),
                    }
                )

        candidates.sort(
            key=lambda item: item.get("keyword_fallback_score", 0.0),
            reverse=True,
        )

        return candidates[:max_results]

    except Exception as exc:
        print(f"[KEYWORD FALLBACK ERROR] {exc}")
        return []


def retrieve_top_k(
    query: str,
    k: int = 10,
) -> List[Dict]:
    store = load_vector_store()

    if store is None:
        return []

    expanded_queries = expand_query(query)

    all_results = []
    seen = set()

    # Retrieve more per query, then deduplicate.
    per_query_k = max(k, 8)

    for expanded_query in expanded_queries:
        try:
            docs_with_scores = store.similarity_search_with_score(
                expanded_query,
                k=per_query_k,
            )

            for doc, score in docs_with_scores:
                metadata = doc.metadata or {}
                chunk_id = metadata.get("chunk_id", -1)

                if chunk_id in seen:
                    continue

                seen.add(chunk_id)

                all_results.append(
                    {
                        "content": doc.page_content,
                        "metadata": metadata,
                        "score": float(score),
                        "retrieval_query": expanded_query,
                    }
                )

        except Exception as exc:
            print(f"[FAISS SEARCH ERROR] {exc}")

    # Add lexical fallback from the whole docstore.
    fallback_results = _keyword_fallback_search(
        query=query,
        existing_ids=seen,
        max_results=5,
    )

    for item in fallback_results:
        chunk_id = item.get("metadata", {}).get("chunk_id", -1)

        if chunk_id not in seen:
            seen.add(chunk_id)
            all_results.append(item)

    all_results.sort(key=lambda item: item.get("score", 9999.0))

    # Return more than k if available because reranker needs candidates.
    return all_results[: max(k, 15)]


def get_all_context(
    max_chars: int = 20000,
) -> str:
    store = load_vector_store()

    if store is None:
        return ""

    try:
        doc_dict = getattr(store.docstore, "_dict", {})
        docs = list(doc_dict.values())

        docs.sort(
            key=lambda doc: (
                doc.metadata.get("source", ""),
                doc.metadata.get("chunk_id", 0),
            )
        )

        context = "\n\n".join(doc.page_content for doc in docs)

        return context[:max_chars]

    except Exception as exc:
        print(f"[CONTEXT ERROR] {exc}")
        return ""


def build_context_from_results(
    results: List[Dict],
    max_chars: int = 6000,
) -> str:
    context = "\n\n".join(
        item.get("content", "")
        for item in results
    )

    return context[:max_chars]


def get_vector_store_stats():
    store = load_vector_store()

    if store is None:
        return {
            "loaded": False,
            "documents": 0,
        }

    try:
        total = getattr(store.index, "ntotal", 0)

        return {
            "loaded": True,
            "documents": total,
        }

    except Exception:
        return {
            "loaded": True,
            "documents": 0,
        }