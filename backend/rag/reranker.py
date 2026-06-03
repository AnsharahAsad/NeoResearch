"""
Hybrid Academic Reranker for NeoResearch.

Purpose:
- Improve retrieval quality after FAISS candidate retrieval
- Combine semantic relevance, vector similarity, keyword coverage, and phrase matching
- Produce a more realistic confidence score

Pipeline:
FAISS Top-K Candidates
↓
CrossEncoder Semantic Scoring
↓
Keyword + Phrase Boosting
↓
Final Ranking
↓
Top Evidence Chunks
"""

from __future__ import annotations

import math
import re

from collections import Counter
from typing import Dict, List

from sentence_transformers import CrossEncoder


_reranker = None


STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for",
    "with", "by", "is", "are", "was", "were", "be", "been",
    "being", "this", "that", "these", "those", "it", "as",
    "at", "from", "into", "about", "what", "which", "who",
    "when", "where", "why", "how", "does", "do", "did",
    "can", "could", "should", "would", "may", "might",
}


def tokenize(text: str) -> List[str]:
    return [
        token.lower()
        for token in re.findall(r"[a-zA-Z0-9]+", text or "")
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]


def keyword_score(query: str, chunk: str) -> float:
    q_tokens = tokenize(query)

    if not q_tokens:
        return 0.0

    unique_query_tokens = set(q_tokens)
    chunk_counts = Counter(tokenize(chunk))

    matched = sum(
        1
        for token in unique_query_tokens
        if token in chunk_counts
    )

    coverage = matched / max(len(unique_query_tokens), 1)

    frequency = sum(
        math.log1p(chunk_counts[token])
        for token in unique_query_tokens
        if token in chunk_counts
    )

    frequency = frequency / max(len(unique_query_tokens), 1)

    return round(
        (0.75 * coverage) + (0.25 * min(frequency, 1.0)),
        4,
    )


def phrase_score(query: str, chunk: str) -> float:
    q_tokens = tokenize(query)
    c_text = " ".join(tokenize(chunk))

    if len(q_tokens) < 2 or not c_text:
        return 0.0

    bigrams = [
        f"{q_tokens[index]} {q_tokens[index + 1]}"
        for index in range(len(q_tokens) - 1)
    ]

    if not bigrams:
        return 0.0

    matches = sum(
        1
        for phrase in bigrams
        if phrase in c_text
    )

    return round(matches / len(bigrams), 4)


def exact_phrase_boost(query: str, chunk: str) -> float:
    query_clean = " ".join(tokenize(query))
    chunk_clean = " ".join(tokenize(chunk))

    if not query_clean or not chunk_clean:
        return 0.0

    if query_clean in chunk_clean:
        return 1.0

    q_tokens = query_clean.split()

    important_phrases = []

    for size in [4, 3, 2]:
        for index in range(0, max(len(q_tokens) - size + 1, 0)):
            phrase = " ".join(q_tokens[index:index + size])
            important_phrases.append(phrase)

    if not important_phrases:
        return 0.0

    matched = sum(
        1
        for phrase in important_phrases
        if phrase in chunk_clean
    )

    return round(matched / len(important_phrases), 4)


def normalize_cross_scores(scores) -> List[float]:
    scores = [float(score) for score in scores]

    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:
        return [0.5 for _ in scores]

    return [
        (score - min_score) / (max_score - min_score)
        for score in scores
    ]


def vector_similarity_from_distance(distance: float) -> float:
    """
    FAISS similarity_search_with_score usually returns lower distance for better matches.
    Convert distance into an approximate similarity between 0 and 1.
    """

    try:
        distance = float(distance)
    except Exception:
        return 0.5

    if distance < 0:
        distance = abs(distance)

    similarity = 1 / (1 + distance)

    return max(0.0, min(1.0, similarity))


def get_reranker() -> CrossEncoder:
    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return _reranker


def rerank_documents(
    query: str,
    documents: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    if not documents:
        return []

    model = get_reranker()

    pairs = [
        [
            query,
            doc.get("content", ""),
        ]
        for doc in documents
    ]

    raw_cross_scores = model.predict(pairs)
    normalized_cross_scores = normalize_cross_scores(raw_cross_scores)

    for doc, raw_cross_score, normalized_cross in zip(
        documents,
        raw_cross_scores,
        normalized_cross_scores,
    ):
        content = doc.get("content", "")

        vector_distance = float(doc.get("score", 0.5))
        vector_similarity = vector_similarity_from_distance(vector_distance)

        keyword = keyword_score(query, content)
        phrase = phrase_score(query, content)
        exact_boost = exact_phrase_boost(query, content)

        final_score = (
            0.35 * normalized_cross
            + 0.25 * vector_similarity
            + 0.22 * keyword
            + 0.13 * phrase
            + 0.05 * exact_boost
        )

        doc["cross_score_raw"] = float(raw_cross_score)
        doc["cross_score"] = round(float(normalized_cross), 4)
        doc["vector_similarity"] = round(float(vector_similarity), 4)
        doc["keyword_score"] = round(float(keyword), 4)
        doc["phrase_score"] = round(float(phrase), 4)
        doc["exact_phrase_boost"] = round(float(exact_boost), 4)
        doc["rerank_score"] = round(float(final_score), 4)

    documents.sort(
        key=lambda item: item.get("rerank_score", 0.0),
        reverse=True,
    )

    return documents[:top_k]


def calculate_rerank_confidence(
    documents: List[Dict],
) -> float:
    """
    Returns confidence as a percentage.
    Uses:
    - top rerank score
    - average top scores
    - gap between best and second-best chunk

    This avoids fake confidence caused by raw CrossEncoder values.
    """

    if not documents:
        return 0.0

    scores = [
        float(doc.get("rerank_score", 0.0))
        for doc in documents
    ]

    top_score = scores[0]
    avg_score = sum(scores[: min(3, len(scores))]) / min(3, len(scores))

    if len(scores) > 1:
        gap = max(0.0, top_score - scores[1])
    else:
        gap = 0.15

    confidence = (
        0.65 * top_score
        + 0.25 * avg_score
        + 0.10 * min(gap * 2, 1.0)
    )

    confidence = max(0.0, min(1.0, confidence))

    return round(confidence * 100, 2)