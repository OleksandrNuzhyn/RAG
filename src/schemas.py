from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    text: str
    page_number: int
    source_file: str
    embedding: list[float] | None = None


class Document(BaseModel):
    file_name: str
    total_pages: int
    total_chunks: int
    chunks: list[DocumentChunk]


class RAGResponse(BaseModel):
    answer: str = Field(description="Відповідь на питання користувача")
    found_in_documents: bool = Field(
        description=(
            "True якщо відповідь базується на наданих фрагментах документу, False якщо інформація відсутня в документах"
        )
    )
    relevant_pages: list[int] = Field(
        description="Номери сторінок де знайдена відповідна інформація"
    )
