import chromadb
from schemas import DocumentChunk


class VectorStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path="chroma_db")
        self.collection = self.client.get_or_create_collection(
            name="pdf_documents", metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return

        ids = [
            f"{chunk.source_file}_{chunk.page_number}_{index}"
            for index, chunk in enumerate(chunks)
        ]
        documents = [chunk.text for chunk in chunks]
        embeddings = [chunk.embedding for chunk in chunks]
        metadatas = [
            {"source": chunk.source_file, "page": chunk.page_number} for chunk in chunks
        ]

        self.collection.add(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

    def delete_file(self, file_name: str) -> None:
        self.collection.delete(where={"source": file_name})

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        include_files: list[str] | None = None,
    ) -> list[DocumentChunk]:

        where_filter = None
        if include_files:
            if len(include_files) == 1:
                where_filter = {"source": include_files[0]}
            else:
                where_filter = {"source": {"$in": include_files}}

        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k, where=where_filter
        )

        chunks: list[DocumentChunk] = []
        if results["documents"]:
            for text, meta in zip(results["documents"][0], results["metadatas"][0]):
                chunks.append(
                    DocumentChunk(
                        text=text,
                        page_number=meta["page"],
                        source_file=meta["source"],
                    )
                )
        return chunks

    def clear(self) -> None:
        self.client.delete_collection("pdf_documents")
        self.collection = self.client.get_or_create_collection(
            name="pdf_documents", metadata={"hnsw:space": "cosine"}
        )

    @property
    def source_files(self) -> list[str]:
        results = self.collection.get(include=["metadatas"])
        if not results["metadatas"]:
            return []

        sources = {m["source"] for m in results["metadatas"] if "source" in m}
        return sorted(list(sources))

    @property
    def is_empty(self) -> bool:
        return self.collection.count() == 0
