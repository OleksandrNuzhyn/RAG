"""Логіка взаємодії з Google Gemini API: ембединги та генерація відповідей."""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from schemas import RAGResponse, SearchQuery

load_dotenv()

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.0-flash"

# Системна інструкція визначає роль та поведінку моделі
SYSTEM_INSTRUCTION = """
Ти — точний та корисний асистент для аналізу документів.
Тебе буде надано фрагменти тексту з PDF-документів та питання користувача.

Твої правила:
1. Відповідай ВИКЛЮЧНО на основі наданих фрагментів документу.
2. Відповідай тією мовою, якою задане питання (українська або англійська).
3. Якщо відповідь НЕ міститься в наданих фрагментах — чітко вкажи це
   та встанови found_in_documents = false.
4. Ніколи не вигадуй та не домислюй факти, яких немає в документах.
5. Завжди вказуй номери сторінок де знайдена інформація.
6. Будь стислим, але вичерпним у своїх відповідях.
""".strip()


def get_embedding(text: str) -> list[float]:
    """
    Отримує векторне представлення (ембединг) тексту через Gemini API.

    Модель gemini-embedding-001 підтримує 100+ мов та повертає
    768-вимірні вектори (output_dimensionality=768).

    Args:
        text: Вхідний текст для ембедингу.

    Returns:
        Список з 768 float-чисел — векторне представлення тексту.

    Raises:
        RuntimeError: При помилці API (ліміт, невалідний ключ тощо).
    """
    try:
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return result.embeddings[0].values
    except Exception as e:
        _handle_api_error(e)


def ask_gemini(query: SearchQuery, context_chunks: list[dict]) -> RAGResponse:
    """
    Надсилає питання разом з контекстними фрагментами до Gemini Flash
    та отримує структуровану відповідь у форматі RAGResponse.

    Параметри генерації:
        temperature=0.1 — низька для точності (пошук у документах, не творчість)
        top_p=0.85      — звужує розподіл, відсікає маловірогідні токени

    Args:
        query: Запит користувача з питанням та top_k.
        context_chunks: Список найрелевантніших фрагментів (без ембедингів).

    Returns:
        RAGResponse — структурована відповідь валідована через Pydantic.

    Raises:
        RuntimeError: При помилці API або невалідній відповіді.
    """
    context_text = "\n\n---\n\n".join(
        f"[Сторінка {c['page_number']} | {c['source_file']}]\n{c['text']}"
        for c in context_chunks
    )

    prompt = (
        f"Фрагменти з документу:\n{context_text}\n\n"
        f"Питання користувача: {query.question}\n\n"
        "Відповідай строго на основі наданих фрагментів."
    )

    try:
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                top_p=0.85,
                max_output_tokens=1024,
                response_mime_type="application/json",
                response_schema=RAGResponse,
            ),
        )
        return RAGResponse.model_validate_json(response.text)

    except ValidationError as e:
        raise RuntimeError(f"❌ Gemini повернув невалідну структуру: {e}")
    except Exception as e:
        _handle_api_error(e)


def _handle_api_error(e: Exception) -> None:
    """
    Обробляє помилки Gemini API та генерує зрозумілі повідомлення.

    Окремо обробляє:
        ResourceExhausted (429): перевищення лімітів Free Tier.
        InvalidArgument (400):   невалідний ключ або формат запиту.
    """
    error_str = str(e).upper()

    if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str or "QUOTA" in error_str:
        raise RuntimeError(
            "⚠️ Перевищено ліміт Free Tier. Зачекайте хвилину та спробуйте знову."
        )
    elif "INVALID_ARGUMENT" in error_str or "API_KEY" in error_str or "400" in error_str:
        raise RuntimeError(
            "❌ Невалідний API-ключ або формат запиту. "
            "Перевірте GEMINI_API_KEY у файлі .env"
        )
    elif "UNAVAILABLE" in error_str or "503" in error_str:
        raise RuntimeError(
            "⚠️ Сервіс Gemini тимчасово недоступний. Спробуйте пізніше."
        )
    else:
        raise RuntimeError(f"❌ Помилка API: {e}")
