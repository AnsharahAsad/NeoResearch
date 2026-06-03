from __future__ import annotations

import os
import tempfile
import traceback
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from services.agent_service import research_agent_service

router = APIRouter()

MAX_PDF_BYTES = 50 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Question to answer from the uploaded PDF content",
    )


def raise_if_failed(result: dict, fallback_message: str) -> dict:
    if not result.get("success", True):
        raise HTTPException(
            status_code=500,
            detail=result.get("error") or fallback_message,
        )

    return result


@router.post("/upload-pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    replace_existing: bool = True,
):
    filename = file.filename or "uploaded.pdf"

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    safe_name = Path(filename).name
    temp_path = None

    try:
        content = await file.read()

        if not content:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

        if len(content) > MAX_PDF_BYTES:
            raise HTTPException(
                status_code=413,
                detail="File too large. Maximum allowed size is 50 MB.",
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        result = research_agent_service.process_pdf(
            file_path=temp_path,
            filename=safe_name,
            replace_existing=replace_existing,
        )

        return {
            "success": True,
            "message": result.get(
                "message",
                f"Successfully uploaded and processed {safe_name}",
            ),
            "filename": safe_name,
            "chunks_added": result.get("chunks", 0),
            "replace_existing": replace_existing,
        }

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(exc)}",
        ) from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@router.post("/ask")
async def ask_question(request: AskRequest):
    try:
        result = research_agent_service.ask_question(request.question)
        return raise_if_failed(result, "Question answering failed.")

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {str(exc)}",
        ) from exc


@router.post("/summarize")
async def summarize_document():
    try:
        result = research_agent_service.summarize()
        return raise_if_failed(result, "Summary generation failed.")

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Summary generation failed: {str(exc)}",
        ) from exc


@router.post("/notes")
async def generate_notes():
    try:
        result = research_agent_service.generate_notes()
        return raise_if_failed(result, "Notes generation failed.")

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Notes generation failed: {str(exc)}",
        ) from exc


@router.get("/status")
async def system_status():
    try:
        return research_agent_service.get_status()

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Status check failed: {str(exc)}",
        ) from exc