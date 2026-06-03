"""
Service layer for NeoResearch.

Responsibilities:
- PDF ingestion
- Metadata storage
- FAISS indexing
- Question answering
- Summarization
- Notes generation
- System health reporting
"""

from __future__ import annotations

import os
import traceback

from sqlalchemy import text

from models.schemas import (
    DocumentMetadata,
    get_db_session,
    init_db,
)

from rag.pdf_processor import extract_and_chunk_pdf
from rag.vector_store import add_to_vector_store, get_vector_store_stats


_db_initialized = False


def _ensure_db() -> None:
    global _db_initialized

    if not _db_initialized:
        init_db()
        _db_initialized = True


class ResearchAgentService:
    def __init__(self):
        _ensure_db()

    # =====================================================
    # PDF INGESTION
    # =====================================================

    def process_pdf(
        self,
        file_path: str,
        filename: str,
        replace_existing: bool = True,
    ):
        chunks = extract_and_chunk_pdf(file_path)

        if not chunks:
            raise ValueError("No readable text was extracted from this PDF.")

        add_to_vector_store(
            chunks=chunks,
            filename=filename,
            replace_existing=replace_existing,
        )

        with get_db_session() as db:
            document = DocumentMetadata(
                filename=filename,
                status="processed",
                chunks_count=len(chunks),
            )

            db.add(document)

        return {
            "success": True,
            "filename": filename,
            "chunks": len(chunks),
            "message": f"{filename} processed successfully.",
        }

    # =====================================================
    # QUESTION ANSWERING
    # =====================================================

    def ask_question(self, question: str):
        try:
            from agents.workflow import process_query

            result = process_query(question)

            if result.get("error"):
                return {
                    "success": False,
                    **result,
                }

            return {
                "success": True,
                **result,
            }

        except Exception as exc:
            traceback.print_exc()

            return {
                "success": False,
                "answer": "",
                "sources": [],
                "confidence": 0.0,
                "confidence_label": "Needs Review",
                "is_valid": False,
                "agent_steps": [],
                "error": str(exc),
            }

    # =====================================================
    # SUMMARIZATION
    # =====================================================

    def summarize(self):
        try:
            from agents.workflow import run_summarizer

            result = run_summarizer()

            if result.get("error"):
                return {
                    "success": False,
                    **result,
                }

            return {
                "success": True,
                **result,
            }

        except Exception as exc:
            traceback.print_exc()

            return {
                "success": False,
                "summary": "",
                "error": str(exc),
            }

    # =====================================================
    # NOTES
    # =====================================================

    def generate_notes(self):
        try:
            from agents.workflow import run_notes_generator

            result = run_notes_generator()

            if result.get("error"):
                return {
                    "success": False,
                    **result,
                }

            return {
                "success": True,
                **result,
            }

        except Exception as exc:
            traceback.print_exc()

            return {
                "success": False,
                "notes": "",
                "error": str(exc),
            }

    # =====================================================
    # STATUS CHECKS
    # =====================================================

    def get_status(self):
        status = {
            "database": False,
            "groq": False,
            "faiss": False,
            "faiss_documents": 0,
            "embedding_model": os.getenv("EMBEDDING_MODEL", "unknown"),
        }

        try:
            with get_db_session() as db:
                db.execute(text("SELECT 1"))

            status["database"] = True

        except Exception:
            traceback.print_exc()

        try:
            key = (os.getenv("GROQ_API_KEY") or "").strip()
            status["groq"] = len(key) > 20

        except Exception:
            traceback.print_exc()

        try:
            vector_stats = get_vector_store_stats()
            status["faiss"] = bool(vector_stats.get("loaded", False))
            status["faiss_documents"] = int(vector_stats.get("documents", 0))

        except Exception:
            traceback.print_exc()

        return status


research_agent_service = ResearchAgentService()