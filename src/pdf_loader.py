"""Завантаження та розбивка PDF-документів на фрагменти для ембедингів."""

from pathlib import Path

import fitz  # PyMuPDF — для підрахунку зображень
import pymupdf4llm  # Розумне розбиття PDF → markdown chunks

from schemas import DocumentChunk, PDFStats


def load_pdf(pdf_path: str, display_name: str | None = None) -> tuple[list[DocumentChunk], PDFStats]:
    """
    Завантажує PDF-файл, підраховує зображення та розбиває текст на фрагменти.

    Використовує pymupdf4llm для layout-aware розбиття (зберігає заголовки,
    структуру сторінок) та fitz для підрахунку проігнорованих зображень.

    Args:
        pdf_path: Шлях до PDF-файлу (може бути тимчасовим).
        display_name: Оригінальна назва файлу для відображення у UI.

    Returns:
        Кортеж: (список фрагментів без ембедингів, статистика файлу).

    Raises:
        RuntimeError: Якщо файл не вдалося відкрити або прочитати.
    """
    try:
        path_str = str(pdf_path)
        file_name = display_name or Path(pdf_path).name

        # ── 1. Підрахунок зображень через fitz ───────────────────
        doc = fitz.open(path_str)
        total_images = 0
        pages_with_images: dict[int, int] = {}

        for page_num, page in enumerate(doc, start=1):
            count = len(page.get_images())
            if count > 0:
                pages_with_images[page_num] = count
                total_images += count

        total_pages = doc.page_count
        doc.close()

        # ── 2. Layout-aware розбиття через pymupdf4llm ───────────
        # page_chunks=True → один chunk на сторінку зі збереженням метаданих
        raw_chunks = pymupdf4llm.to_markdown(path_str, page_chunks=True)

        chunks: list[DocumentChunk] = []
        total_chars = 0

        for idx, raw in enumerate(raw_chunks):
            text = raw.get("text", "").strip()

            # Пропустити майже порожні сторінки (зображення без тексту)
            if len(text) < 30:
                continue

            page_num = raw.get("metadata", {}).get("page", idx + 1)

            chunks.append(DocumentChunk(
                text=text,
                page_number=page_num,
                chunk_index=idx,
                source_file=file_name,
            ))
            total_chars += len(text)

        stats = PDFStats(
            file_name=file_name,
            total_pages=total_pages,
            total_chunks=len(chunks),
            total_images_ignored=total_images,
            pages_with_images=pages_with_images,
            chars_extracted=total_chars,
        )

        return chunks, stats

    except Exception as e:
        name = display_name or Path(pdf_path).name
        raise RuntimeError(f"❌ Не вдалося завантажити '{name}': {e}")
