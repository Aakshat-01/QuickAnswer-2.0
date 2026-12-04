# QuickAnswer 2.0 — Full-Stack AI Assistant with Local RAG

QuickAnswer 2.0 is a self-hosted, full-stack conversational AI assistant (like Claude or ChatGPT) built with **Python + FastAPI + LangGraph** on the backend and **React + TypeScript** on the frontend. Users can sign up/log in, attach one or multiple files directly in chat or the file library, and ask questions grounded in their uploaded files via a complete local RAG pipeline with expandable inline citations, live web search, and structured Markdown/PDF reports 

<!-- Add a screenshot of the chat UI here, e.g.: ![QuickAnswer 2.0 chat UI](docs/screenshot.png) -->

## Evaluation Results

Measured by the built-in evaluation harness on a 30-question gold dataset over 3 documents (factual, multi-hop, and deliberately unanswerable questions). Raw run files are in [`backend/data/eval/`](backend/data/eval/).

| Metric | Result |
|---|---|
| Retrieval Recall@5 | **1.0** |
| Citation Accuracy | **1.0** |
| Groundedness | **0.92** (up from 0.56 — see Design Decisions) |
| Refusal Accuracy | **1.0** |
| p50 / p95 Latency | 5.4 s / 10.6 s |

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
- **Local Offline Embeddings (`all-MiniLM-L6-v2`)**: 384-dimensional embeddings computed locally on CPU via `sentence-transformers` (lazy-loaded, cached, offline after the initial model download), with hybrid NumPy cosine + keyword (IDF) retrieval (`top-k = 5` per document set, similarity floor `0.30`, honest refusal when no chunk clears the floor). Documents indexed by an older embedding model are detected by vector dimension and re-embedded automatically.
- **LangGraph Multi-Agent Runtime**:
  - **Question Rewriter** resolves follow-up references using chat history and rolling summaries.
  - **Router** classifies queries into `DOC_QA` (multi-file RAG), `WEB_QA` (live Google Serper search or general assistant), `REPORT` (map-reduce structured report), or `CHITCHAT`.
  - **Validator** verifies every claim in the draft answer against the full text of its cited chunks using a cross-provider LLM judge (a different provider than the one that generated the answer). Unsupported claims trigger a targeted retry that rewrites only the failing sentences; if they still fail, the answer falls back to an honest refusal.
- **Server-Sent Events (SSE) Streaming**: `POST /api/chats/{chatId}/messages` streams `token`, `replace`, `done` (`{messageId, text, citations, agentRoute, latencyMs}`), and `error` events to the React frontend.
- **30-Question Evaluation Harness**: Measures Retrieval Recall@5, Citation Accuracy, cross-provider Groundedness, Refusal Accuracy, p50/p95 Latency, and would-be API cost.

## Tech Stack

- **Backend**: FastAPI, Uvicorn, SQLite (stdlib), `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy, `pypdf`, LangGraph, `bcrypt`, `PyJWT` 
- **Frontend**: React 18, TypeScript, Vite, React Router, `react-markdown`
- **AI & Search APIs**: Groq  (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`), Google Gemini (`gemini-3.5-flash-lite` fallback & eval judge), Google Serper

## Design Decisions

- **SQLite + on-disk vectors instead of Postgres/pgvector**: at this scale (a handful of users, thousands of chunks), SQLite's single-writer model is not a bottleneck, and NumPy cosine over in-memory matrices is simpler and fast enough. One less service to install means the project runs from a fresh clone with two commands — a deliberate trade of horizontal scalability for zero-setup reproducibility.
- **Local embeddings instead of an embeddings API**: `all-MiniLM-L6-v2` runs on CPU, works offline, and costs nothing per document. Retrieval quality is verified by the eval harness (Recall@5 1.0), not assumed.
- **SSE instead of WebSockets**: chat is a server-to-client token stream with a single client-to-server request. SSE gives that over plain HTTP with automatic reconnection semantics, without WebSocket connection management.
- **Per-claim validation, cross-provider**: the first eval run scored groundedness 0.56 — answers cited the right chunks but added unsupported details. Adding a validator that checks each claim against its cited chunk (judged by a *different* provider than the generator, to avoid self-grading) and retries only the failing sentences raised groundedness to 0.92 while keeping refusal accuracy at 1.0. The cost is latency (the judge call), a trade-off measured and accepted deliberately.
- **Honest refusal as a feature**: when no chunk clears the similarity floor, the assistant says so instead of answering from parametric memory. Refusal accuracy is a first-class eval metric (1.0), not an afterthought.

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

Windows (PowerShell):

```powershell
cd backend
pip install -r requirements.txt
$env:PYTHONPATH = "src"
uvicorn api.app:app --port 8000
```

macOS / Linux (bash):

```bash
cd backend
pip install -r requirements.txt
PYTHONPATH=src uvicorn api.app:app --port 8000
```

### 3. Start the frontend (in a second terminal)

```bash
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
$env:PYTHONPATH = "src"   # bash: PYTHONPATH=src python -m eval.handler --local
python -m eval.handler --local
```

## Tests

28 backend tests (pytest) and frontend tests (Vitest) run in CI via GitHub Actions on every push.

## License

MIT
