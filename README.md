# QuickAnswer 2.0 — Full-Stack AI Assistant with Local RAG

QuickAnswer 2.0 is a self-hosted, full-stack conversational AI assistant (like Claude or ChatGPT) built with **Python + FastAPI + LangGraph** on the backend and **React + TypeScript** on the frontend. Users can sign up/log in, attach one or multiple files directly in chat or the file library, and ask questions grounded in their uploaded files via a complete local RAG pipeline with expandable inline citations, live web search, and structured Markdown/PDF reports 

## Architecture

```mermaid
flowchart TB
  U[Browser: React + TypeScript UI] -->|REST + Bearer JWT| API[FastAPI Backend]
  U -->|POST /api/chats/id/messages SSE stream| API
  U -->|Multipart file upload| API
  API --> AUTH[bcrypt cost 12 + PyJWT 30m access & rotating refresh tokens]
  API --> DB[(SQLite: users, refresh_tokens, documents, chats, chat_documents, messages, usage, evals)]
  API --> ING[Background File Ingestion Worker]
  ING --> EMB[Local sentence-transformers: all-MiniLM-L6-v2 384-dim CPU]
  ING --> FS[(Local Disk: uploads + 384-dim vectors + chunks.json)]
  API --> GRAPH[LangGraph Multi-Agent Runtime]
  GRAPH -->|NumPy Cosine Top-K across chat_documents| FS
  GRAPH -->|Primary Chat & Router| GROQ[Groq API]
  GRAPH -->|Fallback Chat & Eval Judge| GEM[Gemini API]
  GRAPH -->|Live Web Search| SERP[Google Serper API]
```

## Key Features

- **User Accounts & Session Security**: Email + password registration and login with **bcrypt (cost 12)** password hashing, **30-minute HS256 JWT access tokens**, and **rotating refresh tokens** stored hashed in SQLite (`POST /api/auth/refresh`, `POST /api/auth/logout`, automatic 401 token refresh in the frontend).
- **Universal Multi-File Upload + RAG**: Upload **PDF, DOCX, XLSX, CSV/TSV, HTML, Markdown, Code (`.py`, `.ts`, `.js`, `.json`, `.yaml`, `.sql`, etc.), and plain text** (up to 10 MB; PDFs with `< 200` extractable characters fail cleanly as unsupported scanned PDFs). Attach multiple files to any conversation via `chat_documents`.
- **Local Offline Embeddings (`all-MiniLM-L6-v2`)**: 384-dimensional embeddings computed locally on CPU via `sentence-transformers` (lazy-loaded, cached, offline after the initial model download), with NumPy cosine retrieval (`top-k = 5`, similarity floor `0.30`, honest refusal when no chunk clears the floor).
- **LangGraph Multi-Agent Runtime**:
  - **Question Rewriter** resolves follow-up references using chat history and rolling summaries.
  - **Router** classifies queries into `DOC_QA` (multi-file RAG), `WEB_QA` (live Google Serper search or general assistant), `REPORT` (map-reduce structured report), or `CHITCHAT`.
  - **Validator** checks inline citations and enforces honest refusals when context is insufficient (1 retry with stricter prompt, then safe fallback).
- **Server-Sent Events (SSE) Streaming**: `POST /api/chats/{chatId}/messages` streams `token`, `replace`, `done` (`{messageId, text, citations, agentRoute, latencyMs}`), and `error` events to the React frontend.
- **30-Question Evaluation Harness**: Measures Retrieval Recall@5, Citation Accuracy, cross-provider Groundedness, Refusal Accuracy, p50/p95 Latency, and would-be API cost.

## Tech Stack

- **Backend**: FastAPI, Uvicorn, SQLite (stdlib), `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy, `pypdf`, LangGraph, `bcrypt`, `PyJWT` 
- **Frontend**: React 18, TypeScript, Vite, React Router, `react-markdown`
- **AI & Search APIs**: Groq  (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`), Google Gemini (`gemini-3.5-flash-lite` fallback & eval judge), Google Serper

## Quick Start (Local)

### 1. Configure environment variables

Copy `.env.example` to `.env` in the repository root and add your API keys:

```env
GROQ_API_KEY=your-groq-api-key
GEMINI_API_KEY=your-gemini-api-key
GOOGLE_SERPER_API_KEY=your-google-serper-api-key
SECRET_KEY=replace-with-a-32-plus-byte-random-secret-key
```

### 2. Start the backend server

```powershell
cd backend
pip install -r requirements.txt
$env:PYTHONPATH = "src"
uvicorn api.app:app --port 8000
```

### 3. Start the frontend (in a second terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser, create an account, attach one or multiple files, and start chatting!

> **Single-server mode**: After running `npm run build` in `frontend/`, `uvicorn api.app:app --port 8000` serves both the API/SSE stream and the built React UI at `http://localhost:8000`.

## Running Tests & Evaluations

```powershell
# Backend tests (unit, SQLite/local storage, multi-file RAG, auth rotation, SSE)
cd backend
python -m pytest

# Frontend tests + TypeScript production build
cd frontend
npm test
npm run build

# Evaluation harness (30-question gold dataset)
cd backend
$env:PYTHONPATH = "src"
python -m eval.handler --local
```
