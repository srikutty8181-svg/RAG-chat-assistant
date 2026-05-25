import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from app.routes import chat, health, auth
from app.services.indexing_service import index_documents
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Index documents at startup."""
    docs_path = os.environ.get("DOCS_PATH", "docs.json")
    logger.info("Starting document indexing from %s …", docs_path)
    try:
        count = await index_documents(docs_path)
        logger.info("✅  Indexed %d chunks. Ready.", count)
    except Exception as exc:
        logger.error("❌  Indexing failed: %s", exc)
        logger.warning("Server will start but RAG responses may fail.")
    yield


app = FastAPI(
    title="RAG Chat Assistant",
    version="1.0.0",
    description="Production-grade GenAI assistant with RAG",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(health.router)
app.include_router(chat.router)
app.include_router(auth.router)

# Serve frontend
if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
