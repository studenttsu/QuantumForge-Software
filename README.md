# QuantumForge Software — RAG Bot

RAG-бот для корпоративной базы знаний QuantumForge Software

## Описание

Бот отвечает на вопросы сотрудников на основе корпоративной базы знаний (Stellar Void Chronicles — вымышленная вселенная на основе Star Wars с заменёнными терминами). Применяет Few-shot и Chain-of-Thought промптинг, защищён от prompt injection.

**Стек:** Python 3.11 · LangChain · FAISS · OpenRouter · all-MiniLM-L6-v2 · FastAPI · Docker

## Запуск

```bash
# Создать venv и установить зависимости
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# Скопировать .env и заполнить ключи
copy .env.example .env

# Создать индекс
python src/build_index.py

# Запустить API
uvicorn src.api:app --port 8000 --reload
```

API доступен на http://localhost:8000
Swagger UI: http://localhost:8000/docs

Docker:
```bash
docker-compose up --build
```
