"""
Задание 4: FastAPI REST API для RAG-бота.

Endpoints:
    POST /query    — задать вопрос боту
    GET  /health   — проверить состояние сервиса
    GET  /docs     — Swagger UI (автоматически)

Запуск:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import FAISS_INDEX_PATH
from src.rag_chain import RAGChain, get_rag_chain


# ─── Pydantic-модели ────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Вопрос к базе знаний Stellar Void Chronicles",
        example="Кто такой Xarn Velgor?",
    )


class QueryResponse(BaseModel):
    answer: str = Field(description="Ответ бота на вопрос")
    sources: list[str] = Field(
        default_factory=list,
        description="Список источников из базы знаний",
    )
    thinking: Optional[str] = Field(
        default=None,
        description="Chain-of-Thought: шаги рассуждения модели",
    )
    safe: bool = Field(description="True если запрос прошёл фильтры безопасности")
    retrieval_count: int = Field(description="Количество найденных релевантных чанков")
    elapsed_ms: int = Field(description="Время ответа в миллисекундах")


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    index_path: str
    embedding_model: str


# ─── Приложение FastAPI ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузить RAG-цепочку при старте приложения."""
    from src.config import EMBEDDING_MODEL
    app.state.rag_chain = RAGChain()
    try:
        app.state.rag_chain.load()
    except FileNotFoundError as e:
        print(f"ПРЕДУПРЕЖДЕНИЕ: {e}")
        print("Бот будет запущен без индекса. Создайте индекс: python src/build_index.py")
    yield
    # Cleanup при завершении (при необходимости)


app = FastAPI(
    title="RAG Bot — Stellar Void Chronicles",
    description=(
        "RAG-бот для корпоративной базы знаний QuantumForge Software. "
        "Отвечает на вопросы по базе знаний Stellar Void Chronicles, "
        "применяет Few-shot и Chain-of-Thought промптинг, "
        "защищён от prompt injection."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Задать вопрос боту",
    description=(
        "Отправить вопрос RAG-боту. Бот ищет ответ в базе знаний "
        "Stellar Void Chronicles, применяя Few-shot и Chain-of-Thought. "
        "Если ответа нет — честно сообщает об этом."
    ),
)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Основной endpoint для взаимодействия с RAG-ботом.

    Пример запроса:
    ```json
    {"question": "Кто такой Xarn Velgor?"}
    ```
    """
    rag: RAGChain = app.state.rag_chain
    if not rag._loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Индекс не загружен. "
                "Сначала создайте индекс: python src/build_index.py"
            ),
        )

    result = rag.query(request.question)
    return QueryResponse(**result)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Проверить состояние сервиса",
)
async def health() -> HealthResponse:
    """Проверить доступность сервиса и состояние FAISS-индекса."""
    from src.config import EMBEDDING_MODEL

    rag: RAGChain = app.state.rag_chain
    return HealthResponse(
        status="ok",
        index_loaded=rag._loaded,
        index_path=FAISS_INDEX_PATH,
        embedding_model=EMBEDDING_MODEL,
    )


@app.get("/", include_in_schema=False)
async def root():
    return {
        "message": "RAG Bot для QuantumForge Software",
        "docs": "/docs",
        "query_endpoint": "POST /query",
    }
