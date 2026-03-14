"""
Задание 4: RAG-пайплайн с Few-shot и Chain-of-Thought промптингом.

Реализует:
1. Загрузку FAISS-индекса
2. Поиск релевантных чанков по запросу пользователя
3. Формирование промпта с Few-shot примерами и CoT
4. Отправку запроса в YandexGPT
5. Возврат ответа с источниками
"""

import json
import time
from pathlib import Path
from typing import Optional

import httpx
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    SIMILARITY_THRESHOLD,
    TOP_K_RESULTS,
    YANDEX_API_URL,
    YANDEX_API_KEY,
    YANDEX_FOLDER_ID,
    YANDEX_MODEL,
)
from src.safety import (
    build_safe_prompt,
    check_query_safety,
    check_response_safety,
    get_blocked_response,
    get_no_knowledge_response,
)


# Few-shot примеры Q&A из базы знаний Stellar Void Chronicles
FEW_SHOT_EXAMPLES = [
    (
        "Кто такой Xarn Velgor?",
        "Xarn Velgor — бывший Flux Warden, ставший Void Disciple. "
        "Рождённый как Arek Solaren Jr. на планете Varox Prime, он был "
        "чрезвычайно одарён в Synth Flux. После падения на тёмную сторону "
        "стал главным исполнителем воли Sovereign Kalthorn.",
    ),
    (
        "Что такое Synth Flux?",
        "Synth Flux — энергетическое поле, пронизывающее всё живое и связывающее "
        "Stellar Void Chronicles вселенную воедино. Те, кто чувствителен к нему, "
        "могут использовать его для выполнения необычных способностей: телекинеза, "
        "ускорения рефлексов, влияния на разум и многого другого.",
    ),
]


class RAGChain:
    """Основная цепочка RAG для ответа на вопросы."""

    def __init__(self):
        self.vectorstore: Optional[FAISS] = None
        self.embeddings: Optional[HuggingFaceEmbeddings] = None
        self._loaded = False

    def load(self) -> None:
        """Загрузить FAISS-индекс и модель эмбеддингов."""
        if self._loaded:
            return

        index_path = Path(FAISS_INDEX_PATH)
        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS индекс не найден: {index_path}\n"
                "Сначала создайте индекс: python src/build_index.py"
            )

        print(f"Загрузка модели эмбеддингов: {EMBEDDING_MODEL}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        print(f"Загрузка FAISS индекса из: {index_path}")
        self.vectorstore = FAISS.load_local(
            str(index_path),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        self._loaded = True
        print("RAG-цепочка готова к работе.")

    def retrieve(self, query: str, top_k: int = TOP_K_RESULTS) -> list:
        """
        Найти релевантные чанки в FAISS по запросу.

        Returns:
            Список (Document, score) отсортированных по релевантности.
        """
        results = self.vectorstore.similarity_search_with_score(query, k=top_k)

        # Логируем все найденные результаты до фильтрации
        print(f"[RETRIEVE] Запрос: '{query}'")
        for doc, score in results:
            doc_name = doc.metadata.get("doc_name", "unknown")
            print(f"  score={score:.4f}  doc={doc_name}")

        # FAISS с normalize_embeddings=True возвращает L2-расстояние в диапазоне [0, 2].
        # Переводим в косинусное сходство: similarity = 1 - distance/2
        # и фильтруем по порогу SIMILARITY_THRESHOLD (default 0.3)
        filtered = [
            (doc, score)
            for doc, score in results
            if (1.0 - score / 2.0) >= SIMILARITY_THRESHOLD
        ]
        print(f"[RETRIEVE] После фильтрации (threshold={SIMILARITY_THRESHOLD}): {len(filtered)} из {len(results)}")
        return filtered

    def call_llm(self, prompt: str) -> str:
        """Отправить запрос в LLM. Выбирает провайдера по наличию ключей в .env."""
        import os
        from dotenv import load_dotenv
        load_dotenv(override=True)

        openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        yandex_key = os.getenv("YANDEX_API_KEY", "")
        yandex_folder = os.getenv("YANDEX_FOLDER_ID", "")

        if openrouter_key:
            print("[LLM] Используем OpenRouter")
            return self._call_openrouter(prompt, openrouter_key)
        elif anthropic_key:
            print("[LLM] Используем Anthropic Claude")
            return self._call_anthropic(prompt, anthropic_key)
        elif yandex_key and yandex_folder:
            print("[LLM] Используем YandexGPT")
            return self._call_yandex(prompt, yandex_key, yandex_folder)
        else:
            print("[LLM] Нет API ключей — ДЕМО-режим")
            return self._demo_response(prompt)

    def _call_openrouter(self, prompt: str, api_key: str) -> str:
        """Запрос к OpenRouter API (поддерживает бесплатные модели)."""
        import os
        model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct:free")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1000,
        }
        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()["choices"][0]["message"]["content"]
                print(f"[LLM] Ответ получен ({len(result)} символов)")
                return result
        except httpx.HTTPStatusError as e:
            print(f"[LLM] ОШИБКА OpenRouter {e.response.status_code}: {e.response.text}")
            return f"Ошибка API OpenRouter: {e.response.status_code} — {e.response.text[:200]}"
        except Exception as e:
            print(f"[LLM] ОШИБКА OpenRouter: {e}")
            return f"Ошибка: {e}"

    def _call_anthropic(self, prompt: str, api_key: str) -> str:
        """Запрос к Anthropic Claude API."""
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": "claude-haiku-4-5-20251001",
            "max_tokens": 1000,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()["content"][0]["text"]
                print(f"[LLM] Ответ получен ({len(result)} символов)")
                return result
        except httpx.HTTPStatusError as e:
            print(f"[LLM] ОШИБКА Anthropic {e.response.status_code}: {e.response.text}")
            return f"Ошибка API Anthropic: {e.response.status_code}"
        except Exception as e:
            print(f"[LLM] ОШИБКА Anthropic: {e}")
            return f"Ошибка: {e}"

    def _call_yandex(self, prompt: str, api_key: str, folder_id: str) -> str:
        """Запрос к YandexGPT API."""
        import os
        model = os.getenv("YANDEX_MODEL", "yandexgpt-lite")
        headers = {
            "Authorization": f"Api-Key {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "modelUri": f"gpt://{folder_id}/{model}",
            "completionOptions": {"stream": False, "temperature": 0.3, "maxTokens": 1000},
            "messages": [{"role": "user", "text": prompt}],
        }
        try:
            print(f"[LLM] Отправляю запрос в YandexGPT")
            with httpx.Client(timeout=30.0) as client:
                response = client.post(YANDEX_API_URL, headers=headers, json=payload)
                response.raise_for_status()
                result = response.json()["result"]["alternatives"][0]["message"]["text"]
                print(f"[LLM] Ответ получен ({len(result)} символов)")
                return result
        except httpx.HTTPStatusError as e:
            print(f"[LLM] ОШИБКА YandexGPT {e.response.status_code}: {e.response.text}")
            return f"Ошибка API YandexGPT: {e.response.status_code} — {e.response.text[:200]}"
        except Exception as e:
            print(f"[LLM] ОШИБКА YandexGPT: {e}")
            return f"Ошибка: {e}"

    # backward compat alias
    def call_yandex_gpt(self, prompt: str) -> str:
        return self.call_llm(prompt)

    def _demo_response(self, prompt: str) -> str:
        """Демо-ответ при отсутствии API ключа YandexGPT."""
        # В демо-режиме возвращаем имитацию ответа
        if "CONTEXT" in prompt and len(prompt) > 500:
            # Есть контекст — имитируем содержательный ответ
            lines = [l.strip() for l in prompt.split("\n") if l.strip()]
            context_lines = []
            in_context = False
            for line in lines:
                if "<CONTEXT>" in line:
                    in_context = True
                    continue
                if "</CONTEXT>" in line:
                    in_context = False
                    continue
                if in_context and line:
                    context_lines.append(line)

            if context_lines:
                return (
                    "Шаг 1: Анализирую вопрос пользователя.\n"
                    "Шаг 2: В контексте найдена релевантная информация.\n"
                    "Шаг 3: Формулирую ответ на основе контекста.\n\n"
                    f"На основе базы знаний: {context_lines[0][:200]}..."
                )

        return (
            "[ДЕМО-РЕЖИМ] Установите YANDEX_API_KEY и YANDEX_FOLDER_ID в .env "
            "для реальных ответов от YandexGPT."
        )

    def query(self, question: str) -> dict:
        """
        Основной метод: получить ответ на вопрос через RAG-пайплайн.

        Returns:
            dict с полями: answer, sources, thinking, safe, retrieval_count
        """
        start_time = time.time()

        # 1. Pre-filter безопасности
        safety_check = check_query_safety(question)
        if not safety_check.is_safe:
            return {
                "answer": get_blocked_response(safety_check.reason),
                "sources": [],
                "thinking": None,
                "safe": False,
                "retrieval_count": 0,
                "elapsed_ms": int((time.time() - start_time) * 1000),
            }

        # 2. Поиск релевантных чанков
        if not self._loaded:
            self.load()

        retrieved = self.retrieve(question)

        # 3. Проверка: есть ли релевантные результаты
        if not retrieved:
            print(f"[QUERY] Релевантных чанков не найдено для: '{question}'")
            return {
                "answer": get_no_knowledge_response(),
                "sources": [],
                "thinking": None,
                "safe": True,
                "retrieval_count": 0,
                "elapsed_ms": int((time.time() - start_time) * 1000),
            }

        # 4. Формирование контекста из чанков
        context_parts = []
        sources = []
        for doc, score in retrieved:
            doc_name = doc.metadata.get("doc_name", "unknown")
            context_parts.append(f"[Источник: {doc_name}]\n{doc.page_content}")
            if doc_name not in sources:
                sources.append(doc_name)

        context = "\n\n---\n\n".join(context_parts)

        # 5. Построение промпта (с Few-shot и CoT)
        prompt = build_safe_prompt(context, question, FEW_SHOT_EXAMPLES)

        # 6. Запрос к YandexGPT
        llm_response = self.call_yandex_gpt(prompt)

        # 7. Post-filter безопасности ответа
        response_check = check_response_safety(llm_response)
        if not response_check.is_safe:
            return {
                "answer": get_blocked_response(response_check.reason),
                "sources": sources,
                "thinking": None,
                "safe": False,
                "retrieval_count": len(retrieved),
                "elapsed_ms": int((time.time() - start_time) * 1000),
            }

        # 8. Разделяем Chain-of-Thought thinking от финального ответа
        thinking, answer = extract_thinking_and_answer(llm_response)

        return {
            "answer": answer,
            "sources": sources,
            "thinking": thinking,
            "safe": True,
            "retrieval_count": len(retrieved),
            "elapsed_ms": int((time.time() - start_time) * 1000),
        }


def extract_thinking_and_answer(response: str) -> tuple[str, str]:
    """
    Разделить Chain-of-Thought рассуждение от финального ответа.

    Логика: разбиваем по параграфам (пустые строки). Всё до последнего
    параграфа начинающегося с «Шаг N:» — thinking (включая bullet-points
    внутри шагов). Всё после — финальный answer.
    """
    import re

    # Ищем явный разделитель
    separators = [
        "\n\nОтвет:",
        "\n\nФинальный ответ:",
        "\n\nИтог:",
        "\n\nТаким образом,",
        "\n\nВ заключение,",
    ]
    for sep in separators:
        if sep in response:
            parts = response.split(sep, 1)
            thinking = parts[0].strip()
            answer = parts[1].strip()
            return thinking, answer

    # Параграфный подход: разбиваем по пустым строкам
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', response.strip()) if p.strip()]
    step_pattern = re.compile(r'^(Шаг|Step)\s+\d+', re.IGNORECASE)

    last_step_idx = -1
    for i, para in enumerate(paragraphs):
        if step_pattern.match(para):
            last_step_idx = i

    if last_step_idx == -1:
        # Параграфный подход не нашёл шагов — пробуем построчный
        lines = response.strip().split("\n")
        last_step_line_idx = -1
        for i, line in enumerate(lines):
            if step_pattern.match(line.strip()):
                last_step_line_idx = i

        if last_step_line_idx != -1:
            last_line = lines[last_step_line_idx]
            after_colon = last_line[last_line.find(':') + 1:].strip() if ':' in last_line else last_line
            extra = lines[last_step_line_idx + 1:]
            answer = "\n".join([after_colon] + extra).strip() if after_colon else "\n".join(extra).strip()
            thinking = "\n".join(lines[:last_step_line_idx]).strip()
            if answer:
                return thinking, answer

        return "", response.strip()

    thinking = "\n\n".join(paragraphs[:last_step_idx + 1]).strip()
    answer_paras = paragraphs[last_step_idx + 1:]

    if not answer_paras:
        # Шаги — последний контент; берём текст последнего шага как answer
        last_step = paragraphs[last_step_idx]
        answer = last_step[last_step.find(':') + 1:].strip() if ':' in last_step else last_step
        thinking = "\n\n".join(paragraphs[:last_step_idx]).strip()
        return thinking, answer

    return thinking, "\n\n".join(answer_paras).strip()


# Глобальный экземпляр цепочки (lazy loading)
_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    """Получить или создать глобальный экземпляр RAGChain."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
        _rag_chain.load()
    return _rag_chain
