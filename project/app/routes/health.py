from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.vectorstore.store import vector_store
from app.utils.config import get_settings

router = APIRouter(tags=["health"])
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        chunks_indexed=vector_store.size,
        llm_provider=settings.LLM_PROVIDER,
        embedding_provider=settings.EMBEDDING_PROVIDER,
    )
