"""Конфигурация RAG-бота через переменные окружения."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Корневая директория проекта
BASE_DIR = Path(__file__).parent.parent

# YandexGPT
YANDEX_API_KEY: str = os.getenv("YANDEX_API_KEY", "")
YANDEX_FOLDER_ID: str = os.getenv("YANDEX_FOLDER_ID", "")
YANDEX_MODEL: str = os.getenv("YANDEX_MODEL", "yandexgpt-lite")
YANDEX_API_URL: str = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

# Пути
FAISS_INDEX_PATH: str = os.getenv(
    "FAISS_INDEX_PATH", str(BASE_DIR / "faiss_index")
)
KNOWLEDGE_BASE_PATH: str = os.getenv(
    "KNOWLEDGE_BASE_PATH", str(BASE_DIR / "knowledge_base")
)

# Эмбеддинги
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Retrieval
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))

# Разбивка текста
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

# API
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
