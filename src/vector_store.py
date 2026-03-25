"""In-memory векторне сховище на основі numpy для семантичного пошуку."""

import numpy as np

from schemas import DocumentChunk


class VectorStore:
    """
    Простий векторний індекс на основі numpy.

    Зберігає ембединги та фрагменти в пам'яті сесії,
    виконує cosine similarity пошук без зовнішніх залежностей.
    """

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._matrix: np.ndarray | None = None  # форма: (N, 768)

    def add(self, chunks: list[DocumentChunk]) -> None:
        """
        Додає список фрагментів з ембедингами до індексу.

        Args:
            chunks: Фрагменти з заповненим полем embedding.
        """
        if not chunks:
            return

        self._chunks.extend(chunks)
        new_vectors = np.array(
            [c.embedding for c in chunks], dtype=np.float32
        )

        if self._matrix is None:
            self._matrix = new_vectors
        else:
            self._matrix = np.vstack([self._matrix, new_vectors])

    def search(
        self, query_embedding: list[float], top_k: int = 4
    ) -> list[DocumentChunk]:
        """
        Знаходить top_k найбільш схожих фрагментів за cosine similarity.

        Cosine similarity = dot product нормованих векторів.
        Значення 1.0 = ідентичні вектори, 0.0 = перпендикулярні.

        Args:
            query_embedding: Вектор запиту (768 вимірів).
            top_k: Кількість результатів для повернення.

        Returns:
            Список фрагментів відсортованих за релевантністю (спадання).
        """
        if self._matrix is None or not self._chunks:
            return []

        q = np.array(query_embedding, dtype=np.float32)

        row_norms = np.linalg.norm(self._matrix, axis=1, keepdims=True)
        normed_matrix = self._matrix / (row_norms + 1e-8)

        q_norm = q / (np.linalg.norm(q) + 1e-8)
        scores = normed_matrix @ q_norm  # (N,)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self._chunks[i] for i in top_indices]

    def clear(self) -> None:
        """Очищає весь індекс."""
        self._chunks = []
        self._matrix = None

    @property
    def is_empty(self) -> bool:
        """Повертає True якщо індекс порожній."""
        return self._matrix is None

    @property
    def chunk_count(self) -> int:
        """Кількість фрагментів в індексі."""
        return len(self._chunks)

    @property
    def source_files(self) -> list[str]:
        """Унікальні назви завантажених файлів."""
        return list({c.source_file for c in self._chunks})
