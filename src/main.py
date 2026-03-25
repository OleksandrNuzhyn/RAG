import os
import tempfile
from pathlib import Path

import streamlit as st

from core import ask_gemini, get_embedding
from pdf_loader import load_pdf
from schemas import RAGResponse, SearchQuery
from vector_store import VectorStore


def init_session_state() -> None:
    """Ініціалізує змінні стану сесії при першому запуску."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "loaded_files" not in st.session_state:
        st.session_state.loaded_files: dict[str, dict] = {}


def render_sidebar() -> None:
    with st.sidebar:
        st.title("📚 PDF Search")
        st.caption("Семантичний пошуковик у документах")
        st.divider()

        store: VectorStore = st.session_state.vector_store

        col1, col2 = st.columns(2)
        col1.metric("Фрагментів", store.chunk_count)
        col2.metric("Файлів", len(st.session_state.loaded_files))

        if store.source_files:
            st.markdown("**Завантажені файли:**")
            for fname in store.source_files:
                st.markdown(f"📄 {fname}")

        st.divider()

        if st.button("🗑️ Очистити індекс", use_container_width=True):
            store.clear()
            st.session_state.loaded_files = {}
            st.success("Індекс очищено!")
            st.rerun()

        st.divider()

        api_key = os.environ.get("GEMINI_API_KEY", "")
        if api_key:
            st.success("✅ API ключ знайдено")
        else:
            st.error("❌ GEMINI_API_KEY не знайдено у .env")


def tab_documents() -> None:
    """Вкладка завантаження та індексування PDF-документів."""
    st.header("📄 Завантаження документів")

    uploaded_files = st.file_uploader(
        "Оберіть PDF файли",
        type=["pdf"],
        accept_multiple_files=True,
        help="Можна завантажити декілька файлів одночасно",
    )

    if not uploaded_files:
        st.info("👆 Завантажте PDF-файли щоб розпочати роботу")
        return

    store: VectorStore = st.session_state.vector_store

    for uploaded_file in uploaded_files:
        # Пропустити вже проіндексовані файли
        if uploaded_file.name in st.session_state.loaded_files:
            st.success(f"✅ **{uploaded_file.name}** вже є в індексі")
            continue

        st.markdown(f"### 📄 {uploaded_file.name}")

        # Зберегти у тимчасовий файл (pymupdf4llm потребує шлях)
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            with st.spinner("Читання PDF..."):
                chunks, stats = load_pdf(tmp_path, display_name=uploaded_file.name)

            if not chunks:
                st.warning(
                    "⚠️ Не вдалося витягти текст. "
                    "Можливо, це сканований PDF (лише зображення)."
                )
                continue

            # Статистика файлу
            col1, col2, col3 = st.columns(3)
            col1.metric("Сторінок", stats.total_pages)
            col2.metric("Фрагментів", stats.total_chunks)
            col3.metric("Символів", f"{stats.chars_extracted:,}")

            if stats.total_images_ignored > 0:
                pages_list = list(stats.pages_with_images.keys())
                st.info(
                    f"ℹ️ Знайдено **{stats.total_images_ignored}** зображень — "
                    f"проігноровано (пошук працює лише з текстом). "
                    f"Сторінки з зображеннями: {pages_list}"
                )

            # Обчислення ембедингів з прогрес-баром
            progress_bar = st.progress(0, text="Обчислення ембедингів...")

            try:
                for i, chunk in enumerate(chunks):
                    chunk.embedding = get_embedding(chunk.text)
                    progress_bar.progress(
                        (i + 1) / len(chunks),
                        text=f"Ембединги: {i + 1}/{len(chunks)}",
                    )
            except RuntimeError as e:
                progress_bar.empty()
                st.error(str(e))
                continue

            progress_bar.empty()

            store.add(chunks)
            st.session_state.loaded_files[uploaded_file.name] = stats.model_dump()
            st.success(f"✅ **{uploaded_file.name}** додано до індексу!")

        except RuntimeError as e:
            st.error(str(e))
        finally:
            Path(tmp_path).unlink(missing_ok=True)


def tab_search() -> None:
    """Вкладка семантичного пошуку та отримання відповідей від Gemini."""
    st.header("🔍 Семантичний пошук")

    store: VectorStore = st.session_state.vector_store

    if store.is_empty:
        st.warning("⚠️ Спочатку завантажте PDF-документи на вкладці **Документи**")
        return

    question = st.text_area(
        "Задайте питання щодо документів",
        placeholder="Наприклад: Яка головна тема цього документу?",
        height=100,
    )

    col1, col2 = st.columns([3, 1])
    with col2:
        top_k = st.slider(
            "Фрагментів для контексту",
            min_value=1,
            max_value=8,
            value=4,
            help="Скільки найрелевантніших фрагментів передати Gemini",
        )
    with col1:
        search_clicked = st.button(
            "🔍 Знайти відповідь",
            use_container_width=True,
            type="primary",
        )

    if not search_clicked:
        return

    if not question or len(question.strip()) < 3:
        st.warning("Введіть питання (мінімум 3 символи)")
        return

    try:
        query = SearchQuery(question=question.strip(), top_k=top_k)
    except Exception as e:
        st.error(f"❌ Невалідний запит: {e}")
        return

    try:
        with st.spinner("Пошук релевантних фрагментів..."):
            query_embedding = get_embedding(query.question)
            relevant_chunks = store.search(query_embedding, top_k=query.top_k)

        if not relevant_chunks:
            st.warning("Не знайдено релевантних фрагментів у документах")
            return

        with st.spinner("Gemini формує відповідь..."):
            context = [c.model_dump(exclude={"embedding"}) for c in relevant_chunks]
            response: RAGResponse = ask_gemini(query, context)

    except RuntimeError as e:
        st.error(str(e))
        return

    # ── Відображення результату ──────────────────────────────────
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Впевненість", f"{response.confidence:.0%}")
    col2.metric(
        "Сторінки",
        ", ".join(map(str, response.relevant_pages)) if response.relevant_pages else "—",
    )
    if response.found_in_documents:
        col3.success("✅ Знайдено в документах")
    else:
        col3.warning("⚠️ Не знайдено в документах")

    if response.found_in_documents:
        st.success(response.answer)
    else:
        st.warning(response.answer)

    with st.expander(f"📑 Знайдені фрагменти ({len(relevant_chunks)})"):
        for i, chunk in enumerate(relevant_chunks, 1):
            st.markdown(
                f"**Фрагмент {i}** · 📄 `{chunk.source_file}` · "
                f"Сторінка **{chunk.page_number}**"
            )
            preview = chunk.text[:600] + ("…" if len(chunk.text) > 600 else "")
            st.text(preview)
            if i < len(relevant_chunks):
                st.divider()

    if response.follow_up_questions:
        with st.expander("💡 Можливі наступні питання"):
            for q in response.follow_up_questions:
                st.markdown(f"• {q}")


def main() -> None:
    """Точка входу Streamlit-застосунку."""
    st.set_page_config(
        page_title="PDF Semantic Search",
        page_icon="📚",
        layout="wide",
    )

    init_session_state()
    render_sidebar()

    tab1, tab2 = st.tabs(["📄 Документи", "🔍 Пошук"])

    with tab1:
        tab_documents()

    with tab2:
        tab_search()


if __name__ == "__main__":
    main()
