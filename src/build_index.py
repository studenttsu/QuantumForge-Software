"""
Задание 3: Создание векторного FAISS-индекса базы знаний.

Загружает документы из knowledge_base/, разбивает на чанки,
генерирует эмбеддинги с помощью all-MiniLM-L6-v2 и сохраняет
FAISS-индекс в faiss_index/.

Запуск:
    python src/build_index.py
"""

import time
from pathlib import Path

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    KNOWLEDGE_BASE_PATH,
)


def load_documents(knowledge_base_path: str):
    """Загрузить все .md и .txt документы из директории базы знаний."""
    path = Path(knowledge_base_path)
    print(f"Загрузка документов из: {path}")

    loader = DirectoryLoader(
        str(path),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    documents = loader.load()

    # Также грузим .txt файлы если есть
    txt_loader = DirectoryLoader(
        str(path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    try:
        txt_docs = txt_loader.load()
        documents.extend(txt_docs)
    except Exception:
        pass

    print(f"Загружено документов: {len(documents)}")
    return documents


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    """Разбить документы на чанки."""
    print(f"Разбивка на чанки (size={chunk_size}, overlap={chunk_overlap})...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Добавляем метаданные чанкам и префикс имени документа
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        source = chunk.metadata.get("source", "unknown")
        doc_name = Path(source).stem
        chunk.metadata["doc_name"] = doc_name
        # Добавляем имя документа в начало каждого чанка, чтобы все чанки
        # из одного файла были retrievable по имени персонажа/сущности
        if doc_name.replace("_", " ") not in chunk.page_content[:100].lower():
            chunk.page_content = f"[{doc_name}]\n{chunk.page_content}"

    print(f"Получено чанков: {len(chunks)}")
    return chunks


def build_faiss_index(chunks, embedding_model: str, index_path: str):
    """Создать FAISS-индекс из чанков."""
    print(f"Загрузка модели эмбеддингов: {embedding_model}")

    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Генерация эмбеддингов и создание индекса...")
    start_time = time.time()

    vectorstore = FAISS.from_documents(chunks, embeddings)

    elapsed = time.time() - start_time
    print(f"Индекс создан за {elapsed:.1f} секунд")

    # Сохраняем индекс
    index_dir = Path(index_path)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    print(f"Индекс сохранён в: {index_dir}")

    return vectorstore, elapsed


def test_index(vectorstore, test_queries: list):
    """Проверить качество индекса на тестовых запросах."""
    print("\n=== Тестирование индекса ===")

    for query in test_queries:
        print(f"\nЗапрос: '{query}'")
        results = vectorstore.similarity_search_with_score(query, k=3)

        for doc, score in results:
            doc_name = doc.metadata.get("doc_name", "unknown")
            chunk_preview = doc.page_content[:100].replace("\n", " ")
            print(f"  [{score:.4f}] {doc_name}: {chunk_preview}...")


def main():
    print("=" * 60)
    print("RAG Bot — Создание векторного индекса")
    print("=" * 60)

    # 1. Загрузка документов
    documents = load_documents(KNOWLEDGE_BASE_PATH)
    if not documents:
        print("ОШИБКА: Документы не найдены!")
        return

    # 2. Разбивка на чанки
    chunks = split_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)

    # 3. Создание индекса
    vectorstore, elapsed = build_faiss_index(
        chunks, EMBEDDING_MODEL, FAISS_INDEX_PATH
    )

    # 4. Тестирование
    test_queries = [
        "Who is Xarn Velgor?",
        "What is the Void Core Station?",
        "What is Synth Flux?",
    ]
    test_index(vectorstore, test_queries)

    # 5. Статистика
    print("\n=== Статистика индекса ===")
    print(f"Модель эмбеддингов: {EMBEDDING_MODEL}")
    print(f"База знаний: {KNOWLEDGE_BASE_PATH}")
    print(f"Загружено документов: {len(documents)}")
    print(f"Чанков в индексе: {len(chunks)}")
    print(f"Размер чанка: {CHUNK_SIZE} символов")
    print(f"Перекрытие: {CHUNK_OVERLAP} символов")
    print(f"Время генерации: {elapsed:.1f} сек")
    print(f"Индекс сохранён: {FAISS_INDEX_PATH}")
    print("\nГотово! Запустите API: uvicorn src.api:app --reload")


if __name__ == "__main__":
    main()
