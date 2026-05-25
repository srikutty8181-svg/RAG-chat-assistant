# RAG Chat Assistant

A production-grade GenAI-powered Chat Assistant using Retrieval-Augmented Generation (RAG).

---

## Architecture

```
┌───────────────────────────────────────────────────────────────┐
│                         Frontend (HTML/JS)                    │
│   ┌──────────────┐   POST /api/chat    ┌───────────────────┐  │
│   │  Chat UI     │ ──────────────────▶ │   FastAPI Backend  │ │
│   │  (browser)   │ ◀────────────────── │                   │  │
│   └──────────────┘     JSON response   └────────┬──────────┘  │
└────────────────────────────────────────────────┼──────────────┘
                                                 │
                    ┌────────────────────────────┼────────────────┐
                    │            RAG Pipeline    │                │
                    │                            ▼                │
                    │  ┌─────────────┐   ┌─────────────────┐     │
                    │  │  Embedding  │   │  User Question  │     │
                    │  │  Service    │◀──│  (at query time)│     │
                    │  └──────┬──────┘   └─────────────────┘     │
                    │         │ query embedding                   │
                    │         ▼                                   │
                    │  ┌─────────────────────────────┐           │
                    │  │   In-Memory Vector Store     │           │
                    │  │  (cosine similarity search)  │           │
                    │  └──────────────┬──────────────┘           │
                    │                 │ top-K chunks              │
                    │                 ▼                           │
                    │  ┌─────────────────────────────┐           │
                    │  │   Prompt Builder             │           │
                    │  │  context + history + query   │           │
                    │  └──────────────┬──────────────┘           │
                    │                 │                           │
                    │                 ▼                           │
                    │  ┌─────────────────────────────┐           │
                    │  │   LLM API                    │           │
                    │  │  (Claude / OpenAI / Gemini)  │           │
                    │  └──────────────┬──────────────┘           │
                    │                 │ grounded reply            │
                    └─────────────────┼────────────────────────  ┘
                                      ▼
                             JSON Response to client


Indexing Pipeline (runs at startup):
  docs.json ──▶ chunk ──▶ embed ──▶ VectorStore
```

---

## RAG Workflow

### 1. Indexing (startup)
1. Load `docs.json` (10 documents)
2. Chunk each document into 400-word windows with 50-word overlap
3. Call Embedding API for each chunk
4. Store vector + metadata in the in-memory `VectorStore`

### 2. Querying (per request)
1. Embed the user's question using the same embedding model
2. Compute **cosine similarity** against all stored vectors
3. Retrieve top-3 chunks above a similarity threshold of 0.30
4. If no chunks pass the threshold → return safe fallback message
5. Build prompt: `[CONTEXT] + [CONVERSATION HISTORY] + [QUESTION]`
6. Call LLM with temperature 0.2
7. Return reply + metadata (tokens, chunks retrieved)

---

## Embedding Strategy

- **Provider options:** OpenAI `text-embedding-3-small` or Google Gemini `text-embedding-004`
- Both produce dense float vectors
- Cosine similarity formula: `dot(a, b) / (|a| * |b|)`
- Threshold of 0.30 prevents hallucinations when topics are out-of-scope

---

## Similarity Search

```python
def cosine_similarity(a, b):
    return dot(a, b) / (norm(a) * norm(b))
```

- Fully numpy-based, no external vector DB dependency
- Can be replaced with **ChromaDB** or **FAISS** by swapping `app/vectorstore/store.py`
- Scores are logged per request for observability

---

## Prompt Design

```
You are a helpful customer support assistant.
Answer ONLY using the provided context.

===CONTEXT===
[Source: Reset Password | Score: 0.872]
Users can reset their password from Settings > Security…

===CONVERSATION HISTORY===
User: …
Assistant: …

===QUESTION===
How do I reset my password?

Answer:
```

**Reasoning:**
- Context-first prevents hallucination
- History enables multi-turn follow-ups
- Temperature 0.2 keeps answers factual and consistent
- Clear section delimiters reduce prompt ambiguity

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI |
| Frontend | HTML5, CSS3, Vanilla JS |
| Embeddings | Gemini `text-embedding-004` / OpenAI `text-embedding-3-small` |
| Vector Store | In-memory (numpy cosine similarity) |
| LLM | Claude / OpenAI / Gemini / Mistral |
| Auth (bonus) | JWT via `python-jose` + `passlib` |

---

## Project Structure

```
project/
├── app/
│   ├── routes/
│   │   ├── chat.py          # POST /api/chat
│   │   ├── health.py        # GET /health
│   │   └── auth.py          # POST /auth/register, /auth/login (bonus JWT)
│   ├── services/
│   │   ├── rag_service.py   # Orchestrates embed → retrieve → LLM
│   │   ├── embedding_service.py
│   │   ├── llm_service.py   # Multi-provider LLM calls
│   │   ├── indexing_service.py
│   │   └── session_service.py
│   ├── models/
│   │   └── schemas.py       # Pydantic models
│   ├── vectorstore/
│   │   └── store.py         # In-memory cosine similarity store
│   ├── prompts/
│   │   └── templates.py
│   ├── utils/
│   │   ├── config.py
│   │   └── logger.py
│   └── main.py
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── docs.json
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- An API key for at least one LLM provider AND one embedding provider

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/rag-chat-assistant.git
cd rag-chat-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your API keys:

```env
LLM_PROVIDER=claude            # or openai, gemini, mistral
CLAUDE_API_KEY=sk-ant-...

EMBEDDING_PROVIDER=gemini      # or openai
GEMINI_API_KEY=AIza...
```

### 3. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

### 4. Test the API

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"sessionId":"test123","message":"How do I reset my password?"}'
```

---

## Deployment

### Render (recommended)

1. Push to GitHub
2. Create a new Web Service on [Render](https://render.com)
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add environment variables in Render dashboard

### Railway

```bash
railway init
railway up
```

Set env vars in Railway dashboard.

---

## API Reference

### `POST /api/chat`

**Request:**
```json
{
  "sessionId": "abc123",
  "message": "How do I reset my password?"
}
```

**Response:**
```json
{
  "reply": "Users can reset their password from Settings > Security.",
  "tokensUsed": 120,
  "retrievedChunks": 3
}
```

### `GET /health`

```json
{
  "status": "healthy",
  "chunks_indexed": 10,
  "llm_provider": "claude",
  "embedding_provider": "gemini"
}
```

### `POST /auth/register` (bonus)

```json
{ "username": "alice", "password": "secret123" }
```

### `POST /auth/login` (bonus)

```json
{ "username": "alice", "password": "secret123" }
```
Returns: `{ "access_token": "...", "token_type": "bearer" }`

---

## Evaluation Coverage

| Area | Implementation |
|---|---|
| RAG Architecture | Full pipeline: index → embed → retrieve → prompt → LLM |
| Embedding & Similarity | Cosine similarity with numpy, threshold filtering |
| LLM Integration | OpenAI, Gemini, Claude, Mistral with error handling |
| Prompt Design | Context + history + question, temperature 0.2 |
| Frontend UI | Dark-themed chat with loading, suggestions, session |
| Code Quality | Pydantic validation, structured errors, logging |
| Bonus: Auth | JWT register/login via python-jose |
| Bonus: Persistent history | TinyDB for users |
| Bonus: Multi-doc retrieval | All chunks searched across all documents |
