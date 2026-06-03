# NeoResearch – AI-Powered Multi-Agent Research Assistant

## Overview

NeoResearch is an AI-powered research assistant designed to help students, researchers, and professionals understand lengthy academic research papers more efficiently.

The system allows users to:

* Upload research papers in PDF format
* Generate structured summaries
* Ask questions about the paper using Retrieval-Augmented Generation (RAG)
* Generate exam-style research notes
* View source-backed answers with citations
* Validate answer quality using a multi-stage AI workflow

---

# Problem Statement

Modern research papers are becoming increasingly long and complex, often ranging from 20 to 100+ pages.

While commercial AI systems can help analyze documents, they suffer from several limitations:

* Many have strict document size limits
* Most require paid subscriptions
* Long-document analysis is often expensive
* Source grounding is not always reliable
* Research-specific note generation is limited

NeoResearch was built to solve these problems by providing a completely free AI-powered research assistant that can process lengthy research papers using open-source and free-tier technologies.

The system combines:

* PDF Processing
* Retrieval-Augmented Generation (RAG)
* Semantic Search
* Multi-Agent Validation
* Citation-Aware Responses

to create a cost-effective and reliable research companion.

---

# Key Features

## PDF Processing

* Upload academic research papers
* Automatic text extraction
* Metadata preservation
* Page-aware chunking

## Semantic Search

* FAISS Vector Database
* SentenceTransformer embeddings
* Similarity-based retrieval

## Retrieval-Augmented Generation (RAG)

* Context-aware question answering
* Hallucination reduction
* Evidence-based responses

## Hybrid Reranking

Combines:

* Vector similarity
* Cross-Encoder reranking
* Keyword matching
* Phrase matching

to improve retrieval quality.

## Research Paper Summarization

Generates:

* Research Problem
* Motivation
* Methodology
* Contributions
* Findings
* Limitations
* Future Work

## Research Notes Generator

Creates:

* Exam preparation notes
* Definitions
* Key concepts
* Important findings
* Revision points

## Citation-Aware Answers

Answers include:

* Source document
* Page number
* Section metadata

for traceability.

## Confidence Scoring

Each answer receives:

* Confidence score
* Validation status
* Grounding assessment

---

# System Architecture

PDF Upload

↓

PDF Extraction

↓

Text Cleaning

↓

Chunking

↓

Embedding Generation

↓

FAISS Vector Store

↓

Semantic Retrieval

↓

Hybrid Reranker

↓

LLM Reasoning (Groq)

↓

Critic Validation

↓

Citation Generation

↓

Final Response

---

# Tech Stack

## Backend

* FastAPI
* LangGraph
* LangChain
* SQLAlchemy
* PostgreSQL

## AI / NLP

* Groq API
* Llama 3.3 70B Versatile
* Sentence Transformers
* Cross Encoder Reranker

## Vector Database

* FAISS

## Frontend

* HTML
* CSS
* JavaScript

## Deployment

* Docker
* Docker Compose

---

# Project Structure

```text
backend/
│
├── agents/
│   └── workflow.py
│
├── controllers/
│   └── api.py
│
├── rag/
│   ├── pdf_processor.py
│   ├── vector_store.py
│   └── reranker.py
│
├── services/
│   └── agent_service.py
│
├── models/
│   └── schemas.py
│
└── app.py

frontend/
│
├── index.html
├── style.css
└── script.js
```

# Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key

GROQ_MODEL=llama-3.3-70b-versatile

POSTGRES_DB=research_assistant

POSTGRES_USER=postgres

POSTGRES_PASSWORD=your_password

DATABASE_URL=postgresql+psycopg2://postgres:your_password@postgres:5432/research_assistant

FAISS_INDEX_PATH=/app/backend/faiss_index

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

# Running with Docker

## Build and Start

```powershell
docker compose up -d --build
```

## Stop

```powershell
docker compose down
```

## Rebuild After Code Changes

```powershell
docker compose down

docker compose up -d --build --force-recreate
```

## View Logs

```powershell
docker logs ai_research_assistant
```

## Check Running Containers

```powershell
docker ps
```

# Running Without Docker (Recommended for Quick Preview)

Running locally is significantly faster because Docker image rebuilds are avoided.

## Start PostgreSQL Container Only

```powershell
docker compose up -d postgres
```

## Move to Backend

```powershell
cd backend
```

## Create Virtual Environment

```powershell
python -m venv venv
```

## Activate Environment

```powershell
venv\Scripts\activate
```

## Install Dependencies

```powershell
pip install -r requirements.txt
```

## Update DATABASE_URL

Use localhost and port 5433:

```env
DATABASE_URL=postgresql+psycopg2://postgres:your_password@localhost:5433/research_assistant
```

## Run Backend

```powershell
uvicorn app:app --reload
```

Backend:

```text
http://localhost:8000
```

Frontend:

```text
http://localhost:8000/app/
```

---

# API Endpoints

## Upload PDF

```http
POST /api/upload-pdf
```

## Ask Question

```http
POST /api/ask
```

## Generate Summary

```http
POST /api/summarize
```

## Generate Research Notes

```http
POST /api/notes
```

## System Status

```http
GET /api/status
```

---

# Current Limitations

* Single document analysis
* No user authentication
* No chat history persistence
* No multi-document comparison
* Long PDFs may take time to index
* First model load may be slower due to embedding downloads

---

# Future Improvements

* Multi-PDF research workspace
* User authentication
* Persistent conversations
* BM25 + FAISS hybrid retrieval
* Citation highlighting
* PDF page preview
* Research report generation
* Export to PDF/DOCX
* Cloud deployment


---

# License

This project is intended for educational and research purposes.
