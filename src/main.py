import streamlit as st

from core import get_embeddings, ask_gemini
from pdf_loader import load_pdf
from vector_store import VectorStore


def init_session_state() -> None:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "top_k" not in st.session_state:
        st.session_state.top_k = 4


def render_sidebar() -> None:
    with st.sidebar:
        st.title("Центр керування")
        st.divider()

        store: VectorStore = st.session_state.vector_store

        st.session_state.top_k = st.slider(
            "Кількість найближчих фрагментів",
            min_value=1,
            max_value=10,
            value=st.session_state.top_k,
        )

        available_files = store.source_files
        st.session_state.selected_files = st.multiselect(
            "Джерела знань при пошуку:",
            options=available_files,
            default=available_files,
            placeholder="Оберіть файли...",
        )
        st.caption(f"Всього документів: {len(available_files)}")

        st.divider()

        if st.button("Повне очищення бази", type="secondary", use_container_width=True):
            store.clear()
            st.session_state.chat_history = []
            st.success("Базу очищено")
            st.rerun()


def tab_documents() -> None:
    store: VectorStore = st.session_state.vector_store

    uploaded_files = st.file_uploader(
        "Оберіть нові PDF файли", type=["pdf"], accept_multiple_files=True
    )

    if "just_added" not in st.session_state:
        st.session_state.just_added = set()

    if uploaded_files:
        for file in uploaded_files:
            if file.name in store.source_files:
                if file.name not in st.session_state.just_added:
                    st.info(f"Файл '{file.name}' вже є у базі")
                continue

            with st.container():
                try:
                    pdf_bytes = file.read()
                    result = load_pdf(pdf_bytes, file_name=file.name)

                    texts = [c.text for c in result.chunks]
                    embeddings = get_embeddings(texts, task_type="RETRIEVAL_DOCUMENT")
                    for chunk, emb in zip(result.chunks, embeddings):
                        chunk.embedding = emb
                    store.add(result.chunks)

                    st.success(
                        f"{file.name}: {result.total_pages} сторінок, {result.total_chunks} фрагментів додано"
                    )

                    st.session_state.just_added.add(file.name)
                except Exception as e:
                    st.error(f"Помилка {file.name}: {str(e)}")

    st.divider()
    if store.source_files:
        st.subheader("Документи у базі")
        for filename in store.source_files:
            col_name, col_del = st.columns([0.85, 0.15])
            with col_name:
                st.markdown(f"- **{filename}**")
            with col_del:
                if st.button(
                    "Видалити",
                    key=f"del_{filename}",
                    type="secondary",
                    use_container_width=True,
                ):
                    store.delete_file(filename)
                    st.session_state.just_added.discard(filename)
                    st.rerun()


def tab_chat() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "info" in msg:
                st.markdown(f"***\n{msg['info']}")

    if (
        st.session_state.chat_history
        and st.session_state.chat_history[-1]["role"] == "user"
    ):
        last_question = st.session_state.chat_history[-1]["content"]
        with st.chat_message("assistant"):
            try:
                with st.spinner("Аналіз..."):
                    store = st.session_state.vector_store
                    query_emb = get_embeddings(
                        [last_question], task_type="RETRIEVAL_QUERY"
                    )[0]
                    relevant = store.search(
                        query_emb,
                        top_k=st.session_state.top_k,
                        include_files=st.session_state.selected_files,
                    )

                    if not relevant:
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": "Інформації не знайдено."}
                        )
                        st.rerun()

                    context = [c.model_dump(exclude={"embedding"}) for c in relevant]
                    resp = ask_gemini(
                        last_question,
                        context,
                        history=st.session_state.chat_history[:-1],
                    )

                    source_info = []
                    if resp.found_in_documents and relevant:
                        files = ", ".join(sorted(set(c.source_file for c in relevant)))
                        source_info.append(f"Файли: **{files}**")
                        if resp.relevant_pages:
                            pages = ", ".join(
                                map(str, sorted(set(resp.relevant_pages)))
                            )
                            source_info.append(f"Сторінки: **{pages}**")

                    info_text = (
                        "  \n".join(source_info)
                        if source_info
                        else "Джерело: Відсутнє у тексті"
                    )

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": resp.answer, "info": info_text}
                    )
                    st.rerun()
            except Exception as e:
                st.error(f"Помилка: {e}")

    if question := st.chat_input("Задайте питання..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="RAG AI Assistant", layout="wide", initial_sidebar_state="expanded"
    )
    init_session_state()
    render_sidebar()

    t1, t2 = st.tabs(["Керування документами", "Інтелектуальний чат"])

    with t1:
        tab_documents()
    with t2:
        tab_chat()


if __name__ == "__main__":
    main()
