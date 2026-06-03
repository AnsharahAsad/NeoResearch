"""
Optimized LangGraph workflow for NeoResearch.

Focus:
- Less vague answers
- Better confidence calibration
- Faster QA with FAISS top 10 + reranker top 5
- Clear refusal only for genuinely irrelevant/gibberish queries
"""

from __future__ import annotations

import os
import re
import traceback
from typing import Dict, List, TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from rag.vector_store import get_all_context, retrieve_top_k
from rag.reranker import rerank_documents, calculate_rerank_confidence


class GraphState(TypedDict, total=False):
    query: str
    chunks: List[Dict]
    answer: str
    citations: List[str]
    critique: str
    confidence: float
    is_valid: bool
    should_answer: bool


_llm = None


STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "by", "is", "are",
    "was", "were", "be", "been", "being", "this", "that", "these", "those", "it", "as", "at",
    "from", "into", "about", "what", "which", "who", "when", "where", "why", "how", "does", "do",
    "did", "can", "could", "should", "would", "may", "might", "paper", "study", "research", "result",
    "results", "show", "shows", "also", "use", "used", "using", "give", "tell", "explain", "define",
}


def _terms(text: str) -> set[str]:
    return {
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]+", text)
        if len(word) > 2 and word.lower() not in STOPWORDS
    }


def looks_like_gibberish(text: str) -> bool:
    cleaned = text.strip().lower()

    if len(cleaned) < 3:
        return True

    tokens = re.findall(r"[a-zA-Z]+", cleaned)

    if not tokens:
        return True

    meaningful_tokens = [token for token in tokens if len(token) > 2]

    if not meaningful_tokens:
        return True

    for token in meaningful_tokens:
        vowel_count = sum(1 for char in token if char in "aeiou")
        vowel_ratio = vowel_count / max(len(token), 1)

        if len(token) >= 8 and vowel_ratio < 0.20:
            return True

    if re.search(r"(.)\1{4,}", cleaned):
        return True

    return False


def get_confidence_label(confidence: float) -> str:
    if confidence >= 0.80:
        return "Highly Grounded"

    if confidence >= 0.60:
        return "Grounded"

    if confidence >= 0.35:
        return "Partially Grounded"

    return "Needs Review"


def get_llm() -> ChatGroq:
    global _llm

    if _llm is not None:
        return _llm

    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    model_name = (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip()

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env and restart Docker.")

    _llm = ChatGroq(
        api_key=api_key,
        model_name=model_name,
        temperature=0.0,
        max_tokens=1100,
    )

    return _llm


def check_llm_status() -> Dict:
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    model_name = (os.getenv("GROQ_MODEL") or "").strip()

    return {
        "groq_key_loaded": bool(api_key),
        "groq_model": model_name or "not_set",
    }


def _format_context(chunks: List[Dict]) -> str:
    formatted = []

    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {}) or {}

        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "N/A")
        section = metadata.get("section", "Unknown section")
        content = chunk.get("content", "").strip()

        formatted.append(
            f"[Source {index}: {source}, page {page}, section: {section}]\n{content}"
        )

    return "\n\n---\n\n".join(formatted)


def retrieve_node(state: GraphState) -> GraphState:
    query = (state.get("query") or "").strip()

    if not query:
        return {
            "chunks": [],
            "critique": "Question was empty.",
            "confidence": 0.0,
            "should_answer": False,
        }

    if looks_like_gibberish(query):
        return {
            "chunks": [],
            "answer": "Please enter a meaningful question related to the uploaded document.",
            "critique": "Rejected gibberish or meaningless query before retrieval.",
            "confidence": 0.0,
            "is_valid": False,
            "should_answer": False,
        }

    retrieved_chunks = retrieve_top_k(query, k=10)
    reranked_chunks = rerank_documents(query, retrieved_chunks, top_k=5)
    confidence = calculate_rerank_confidence(reranked_chunks) / 100

    return {
        "chunks": reranked_chunks,
        "confidence": confidence,
        "should_answer": True,
    }


def qa_node(state: GraphState) -> GraphState:
    should_answer = state.get("should_answer", True)

    if not should_answer:
        return {
            "answer": state.get(
                "answer",
                "Please enter a meaningful question related to the uploaded document.",
            )
        }

    query = (state.get("query") or "").strip()
    chunks = state.get("chunks", [])

    if not chunks:
        return {
            "answer": "I could not find relevant evidence in the uploaded document for this question.",
            "confidence": 0.0,
        }

    context = _format_context(chunks)

    prompt = f"""
You are NeoResearch, an academic AI research assistant.

Answer the user's question using ONLY the uploaded research paper context.

Rules:
1. Start with the direct answer immediately.
2. Use only the provided context.
3. Do not use outside knowledge.
4. Do not be overly cautious.
5. If relevant evidence exists, answer confidently and clearly.
6. Only say the context is insufficient when the retrieved context truly does not contain the answer.
7. Do not say "partially answers" unless the answer is genuinely incomplete.
8. Cite important claims using [Source 1], [Source 2], etc.
9. If the question asks for a list, use bullet points.
10. If the question asks for a definition, give the definition first, then one short explanation.
11. Do not invent citations, page numbers, methods, datasets, or results.

Context:
{context}

Question:
{query}

Answer:
""".strip()

    response = get_llm().invoke(prompt)

    return {
        "answer": response.content.strip(),
    }


def critic_node(state: GraphState) -> GraphState:
    answer = (state.get("answer") or "").strip()
    query = (state.get("query") or "").strip()
    chunks = state.get("chunks", [])
    current_confidence = float(state.get("confidence", 0.0))
    should_answer = state.get("should_answer", True)

    if not should_answer:
        return {
            "is_valid": False,
            "critique": state.get("critique", "Rejected before retrieval."),
            "confidence": 0.0,
        }

    if not answer:
        return {
            "is_valid": False,
            "critique": "Answer is empty.",
            "confidence": 0.0,
        }

    refusal_markers = [
        "do not have enough information",
        "don't have enough information",
        "not enough information",
        "cannot answer",
        "could not find relevant evidence",
        "context truly does not contain",
    ]

    weak_markers = [
        "does not explicitly",
        "not clearly mentioned",
        "more information would be required",
        "not provided",
    ]

    context_text = " ".join(chunk.get("content", "") for chunk in chunks)

    query_terms = _terms(query)
    answer_terms = _terms(answer)
    context_terms = _terms(context_text)

    query_coverage = len(query_terms & context_terms) / max(len(query_terms), 1)
    answer_grounding = len(answer_terms & context_terms) / max(len(answer_terms), 1)

    grounding_confidence = round(
        (0.40 * query_coverage) + (0.60 * answer_grounding),
        2,
    )

    final_confidence = round(
        (0.70 * current_confidence) + (0.30 * grounding_confidence),
        2,
    )

    answer_lower = answer.lower()

    if any(marker in answer_lower for marker in refusal_markers):
        final_confidence = min(final_confidence, 0.25)

    elif any(marker in answer_lower for marker in weak_markers):
        final_confidence = min(final_confidence, 0.45)

    is_valid = final_confidence >= 0.45

    return {
        "is_valid": is_valid,
        "critique": get_confidence_label(final_confidence),
        "confidence": final_confidence,
    }


def citation_node(state: GraphState) -> GraphState:
    confidence = float(state.get("confidence", 0.0))

    if confidence < 0.35:
        return {
            "citations": [],
        }

    citations = []
    seen = set()

    for index, chunk in enumerate(state.get("chunks", []), start=1):
        metadata = chunk.get("metadata", {}) or {}

        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "N/A")
        section = metadata.get("section", "Unknown section")

        key = (source, page, section)

        if key in seen:
            continue

        citations.append(f"[Source {index}] {source}, page {page}, section: {section}")
        seen.add(key)

    return {
        "citations": citations,
    }


workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("qa", qa_node)
workflow.add_node("critic", critic_node)
workflow.add_node("citation", citation_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "qa")
workflow.add_edge("qa", "critic")
workflow.add_edge("critic", "citation")
workflow.add_edge("citation", END)

qa_app = workflow.compile()


def process_query(query: str) -> Dict:
    try:
        result = qa_app.invoke({"query": query})
        confidence = float(result.get("confidence", 0.0))

        sources = result.get("citations", [])

        if confidence < 0.35:
            sources = []

        return {
            "answer": result.get("answer", ""),
            "sources": sources,
            "confidence": confidence,
            "confidence_label": get_confidence_label(confidence),
            "is_valid": confidence >= 0.45,
            "agent_steps": [
                "Retrieved top 10 candidate chunks from FAISS",
                "Reranked chunks using hybrid academic reranker",
                f"Selected {len(result.get('chunks', []))} strongest evidence chunks",
                "Generated a context-only answer",
                f"Critic validation: {result.get('critique', '')}",
                "Mapped citations to source pages and sections",
            ],
        }

    except Exception as exc:
        traceback.print_exc()

        return {
            "answer": "",
            "sources": [],
            "confidence": 0.0,
            "confidence_label": "Needs Review",
            "is_valid": False,
            "agent_steps": [],
            "error": str(exc),
        }


def run_summarizer() -> Dict:
    try:
        context = get_all_context(max_chars=30000)

        if not context:
            return {
                "summary": "No uploaded document content is available to summarize.",
            }

        prompt = f"""
You are NeoResearch, an academic research assistant.

Summarize the uploaded research paper using ONLY the document content below.

Use this exact structure:

## Title / Main Topic
## Research Problem
## Motivation
## Methodology / Approach
## Key Contributions
## Key Findings
## Datasets / Models / Tools Mentioned
## Limitations
## Future Work / Open Challenges
## Short Conclusion

Important rules:
- Use only the document content.
- Do not add outside facts.
- Do not invent missing details.
- Keep the summary academic but easy to understand.
- Prefer concise bullet points where possible.

Document Content:
{context}

Summary:
""".strip()

        response = get_llm().invoke(prompt)

        return {
            "summary": response.content.strip(),
        }

    except Exception as exc:
        traceback.print_exc()

        return {
            "summary": "",
            "error": str(exc),
        }


def run_notes_generator() -> Dict:
    try:
        context = get_all_context(max_chars=30000)

        if not context:
            return {
                "notes": "No uploaded document content is available to generate notes.",
            }

        prompt = f"""
You are NeoResearch, an academic notes generator.

Generate exam-style research notes from the uploaded paper.

Use this exact structure:

## 1. Core Idea
## 2. Important Definitions
## 3. Key Concepts
## 4. Architecture / Frameworks
## 5. Methods / Techniques
## 6. Datasets / Benchmarks / Metrics
## 7. Advantages / Contributions
## 8. Limitations / Challenges
## 9. Future Directions
## 10. Quick Revision Points

Rules:
- Use only the document content.
- Do not invent information.
- Prefer bullet points.
- Keep it useful for students preparing for exams or presentations.

Document Content:
{context}

Research Notes:
""".strip()

        response = get_llm().invoke(prompt)

        return {
            "notes": response.content.strip(),
        }

    except Exception as exc:
        traceback.print_exc()

        return {
            "notes": "",
            "error": str(exc),
        }