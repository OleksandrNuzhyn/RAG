"""Pydantic схеми для валідації даних та структурованої відповіді Gemini."""

from typing import Optional

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Один фрагмент тексту з PDF-документу."""

    text: str
    page_number: int
    chunk_index: int
    source_file: str
    embedding: Optional[list[float]] = None


class PDFStats(BaseModel):
    """Статистика завантаженого PDF-файлу."""

    file_name: str
    total_pages: int
    total_chunks: int
    total_images_ignored: int
    pages_with_images: dict[int, int]  # {номер_сторінки: кількість_зображень}
    chars_extracted: int


class SearchQuery(BaseModel):
    """Запит користувача для семантичного пошуку."""

    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


class RAGResponse(BaseModel):
    """
    Структурована відповідь від Gemini на основі знайдених фрагментів документу.
    Використовується як response_schema для стабільного JSON-виводу моделі.
    """

    answer: str = Field(
        description="Розгорнута відповідь на питання користувача"
    )
    found_in_documents: bool = Field(
        description=(
            "True якщо відповідь базується на наданих фрагментах документу, "
            "False якщо інформація відсутня в документах"
        )
    )
    relevant_pages: list[int] = Field(
        description="Номери сторінок де знайдена відповідна інформація"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Оцінка впевненості у відповіді від 0.0 до 1.0",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="2-3 додаткові питання для глибшого вивчення теми",
    )
