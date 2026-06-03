"""
PDF extraction, cleaning, section detection, and chunking for NeoResearch.

Responsibilities:
- Extract text page by page
- Clean noisy PDF artifacts
- Preserve page numbers for citations
- Detect academic section headings safely
- Generate section-aware chunks for retrieval
"""

from __future__ import annotations

import os
import re
from typing import Dict, List

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROMAN_NUMERAL_RE = r"(I|II|III|IV|V|VI|VII|VIII|IX|X)"

GENERIC_SECTION_WORDS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "literature review",
    "methodology",
    "method",
    "methods",
    "approach",
    "proposed method",
    "system design",
    "architecture",
    "implementation",
    "experiments",
    "experimental setup",
    "evaluation",
    "results",
    "discussion",
    "analysis",
    "limitations",
    "future work",
    "conclusion",
    "references",
    "bibliography",
    "appendix",
    "acknowledgements",
    "acknowledgments",
}


def clean_text(text: str, remove_references: bool = False) -> str:
    if not text:
        return ""

    text = text.replace("\u000c", " ")
    text = text.replace("￾", "")

    # Fix hyphenated words across line breaks.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Remove standalone page numbers.
    text = re.sub(r"(?m)^\s*\d+\s*$", "", text)

    # Remove obvious repeated PDF artifacts.
    text = re.sub(r"(?im)^arxiv:\S+.*$", "", text)
    text = re.sub(r"(?im)^preprint.*$", "", text)
    text = re.sub(r"(?im)^copyright.*$", "", text)

    # Normalize whitespace.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    if remove_references:
        text = re.sub(
            r"(?is)\n\s*(references|bibliography|works cited)\s*\n.*$",
            "",
            text,
        )

    return text.strip()


def normalize_heading(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()

    # Remove common heading prefixes.
    line = re.sub(r"^\d+(\.\d+)*\.?\s+", "", line)
    line = re.sub(r"^[A-Z]\.\s+", "", line)
    line = re.sub(rf"^{ROMAN_NUMERAL_RE}\.\s+", "", line, flags=re.IGNORECASE)

    return line.strip(" :-")


def is_probable_heading(line: str) -> bool:
    original = line.strip()

    if not original:
        return False

    cleaned = normalize_heading(original)
    lower = cleaned.lower()

    if len(cleaned) < 4 or len(cleaned) > 90:
        return False

    reject_patterns = [
        r"@",
        r"\.com",
        r"\.edu",
        r"\.org",
        r"^\d+\s+[A-Z][a-z]+",
        r"^fig\.?\s*\d+",
        r"^figure\s*\d+",
        r"^table\s+[ivx\d]+",
        r"courtesy of",
        r"arxiv:",
        r"^\[\d+\]",
        r"doi:",
        r"http",
        r"www\.",
    ]

    if any(re.search(pattern, original, re.IGNORECASE) for pattern in reject_patterns):
        return False

    if lower in GENERIC_SECTION_WORDS:
        return True

    # Numbered heading: "1 Introduction", "2.1 Methodology"
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z][A-Za-z0-9 /&,\-()’']+$", original):
        return True

    # Roman heading: "II. RELATED WORK"
    if re.match(rf"^{ROMAN_NUMERAL_RE}\.\s+[A-Z][A-Za-z0-9 /&,\-()’']+$", original, re.IGNORECASE):
        return True

    # Letter heading: "A. Data Cleaning"
    if re.match(r"^[A-Z]\.\s+[A-Z][A-Za-z0-9 /&,\-()’']+$", original):
        return True

    # Short all-caps heading.
    if original.isupper() and 1 <= len(original.split()) <= 8:
        return True

    # Title Case heading with limited words.
    words = cleaned.split()
    if 2 <= len(words) <= 8:
        title_like_words = sum(1 for word in words if word[:1].isupper())
        if title_like_words / len(words) >= 0.75 and not original.endswith("."):
            return True

    return False


def extract_section_from_page(text: str, previous_section: str = "Unknown") -> str:
    current_section = previous_section

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if is_probable_heading(line):
            current_section = normalize_heading(line)

    return current_section


def extract_pages(pdf_path: str) -> List[Dict]:
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            try:
                raw_text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
                cleaned_text = clean_text(raw_text)

                if cleaned_text:
                    pages.append(
                        {
                            "page": page_number,
                            "text": cleaned_text,
                        }
                    )

            except Exception as exc:
                print(f"[PDF WARNING] Could not extract page {page_number}: {exc}")

    return pages


def extract_and_chunk_pdf(pdf_path: str) -> List[Dict]:
    pages = extract_pages(pdf_path)

    if not pages:
        return []

    document_name = os.path.basename(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=90,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    chunk_id = 0
    current_section = "Unknown"

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]

        current_section = extract_section_from_page(
            text=page_text,
            previous_section=current_section,
        )

        page_chunks = splitter.split_text(page_text)

        for chunk in page_chunks:
            chunk = chunk.strip()

            if len(chunk) < 80:
                continue

            chunks.append(
                {
                    "text": chunk,
                    "page": page_number,
                    "chunk_id": chunk_id,
                    "document": document_name,
                    "section": current_section,
                }
            )

            chunk_id += 1

    return chunks


def extract_full_text(pdf_path: str) -> str:
    pages = extract_pages(pdf_path)

    return "\n\n".join(page["text"] for page in pages)