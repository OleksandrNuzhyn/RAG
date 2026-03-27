import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from schemas import RAGResponse

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

BATCH_SIZE = 100
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
SYSTEM_INSTRUCTION = """
Ти - точний та корисний асистент для аналізу документів.
Тобі буде надано фрагменти тексту з PDF-документів та питання користувача.

Твої правила:
1. Відповідай ВИКЛЮЧНО на основі наданих фрагментів документу.
2. Відповідай тією мовою, якою задане питання (українська або англійська).
3. Якщо відповідь НЕ міститься в наданих фрагментах — чітко вкажи це
   та встанови found_in_documents = false.
4. Ніколи не вигадуй та не домислюй факти, яких немає в документах.
5. Завжди вказуй номери сторінок де знайдена інформація.
"""


def get_embeddings(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:
    if not texts:
        return []

    all_embeddings = []

    try:
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]

            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=768, task_type=task_type
                ),
            )
            all_embeddings.extend([emb.values for emb in result.embeddings])

        return all_embeddings
    except Exception as e:
        handle_api_error(e)


def ask_gemini(
    question: str, context_chunks: list[dict], history: list[dict] = None
) -> RAGResponse:
    context_text = "\n\n\n".join(
        f"[Сторінка {context_chunk['page_number']} | {context_chunk['source_file']}]\n{context_chunk['text']}"
        for context_chunk in context_chunks
    )

    messages = []
    if history:
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            messages.append({"role": role, "parts": [{"text": msg["content"]}]})

    prompt = f"Фрагменти з документу:\n{context_text}\nПитання користувача:\n{question}"
    messages.append({"role": "user", "parts": [{"text": prompt}]})

    try:
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=RAGResponse,
                temperature=0.0,
            ),
        )
        return RAGResponse.model_validate_json(response.text)
    except ValidationError as e:
        raise RuntimeError(f"Gemini повернув невалідну структуру: {e}")
    except Exception as e:
        handle_api_error(e)


def handle_api_error(e: Exception) -> None:
    error_str = str(e).upper()

    if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str or "QUOTA" in error_str:
        raise RuntimeError(
            "Перевищено ліміт Free Tier. Зачекайте хвилину та спробуйте знову"
        )
    elif (
        "INVALID_ARGUMENT" in error_str or "API_KEY" in error_str or "400" in error_str
    ):
        raise RuntimeError(
            "Невалідний API-ключ або формат запиту. "
            "Перевірте GEMINI_API_KEY у файлі .env"
        )
    elif "UNAVAILABLE" in error_str or "503" in error_str:
        raise RuntimeError("Сервіс Gemini тимчасово недоступний")
    else:
        print(
            f"[CRITICAL ERROR] Неочікувана помилка API: {error_str}\nПовний текст: {e}"
        )
        raise RuntimeError(f"Помилка API (дивіться логи): {e}")
