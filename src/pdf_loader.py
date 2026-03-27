import fitz
from schemas import Document, DocumentChunk


def load_pdf(pdf_bytes: bytes, file_name: str) -> Document:
    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = document.page_count

        chunks: list[DocumentChunk] = []

        for index, page in enumerate(document):
            text = page.get_text().strip()

            if len(text) < 10:
                continue

            chunks.append(
                DocumentChunk(
                    text=text,
                    page_number=index + 1,
                    source_file=file_name,
                )
            )

        document.close()

        return Document(
            file_name=file_name,
            total_pages=total_pages,
            total_chunks=len(chunks),
            chunks=chunks,
        )
    except Exception as e:
        raise RuntimeError(f"Не вдалося завантажити '{file_name}': {e}")
