# 📚 PDF Semantic Search

Локальний семантичний пошуковик у PDF-документах з використанням **Google Gemini API**.

## Опис

Застосунок дозволяє завантажувати PDF-документи та задавати питання природною мовою (українською або англійською). Система:

1. Розбиває документи на фрагменти за допомогою `pymupdf4llm` (layout-aware)
2. Створює векторні ембединги для кожного фрагменту через `gemini-embedding-001`
3. При запиті обчислює cosine similarity та знаходить найрелевантніші фрагменти
4. Передає їх до `gemini-2.0-flash` у вигляді контексту
5. Повертає структуровану відповідь (Pydantic `RAGResponse`) з впевненістю та джерелами

## Вимоги

- Python 3.12+
- Google Gemini API ключ (безкоштовний на [aistudio.google.com](https://aistudio.google.com/))

## Встановлення

```bash
# 1. Створити та активувати віртуальне середовище
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Встановити залежності
pip install -r requirements.txt

# 3. Створити файл .env з API ключем
echo GEMINI_API_KEY=your_key_here > .env
```

## Запуск

```bash
streamlit run main.py
```

Відкрийте браузер: **http://localhost:8501**

## Запуск тестів

```bash
pytest tests/ -v
```

## Використання

### Вкладка «Документи»
1. Натисніть **Browse files** та оберіть один або кілька PDF
2. Зачекайте поки система обчислить ембединги (прогрес-бар)
3. Перевірте статистику: кількість фрагментів, символів, зображень

### Вкладка «Пошук»
1. Введіть питання природною мовою
2. Оберіть кількість фрагментів для контексту (1–8)
3. Натисніть **Знайти відповідь**
4. Перегляньте відповідь, рівень впевненості та джерельні сторінки

## Файлова структура

```
pdf-semantic-search/
├── requirements.txt     ← залежності
├── .env                 ← GEMINI_API_KEY (не в git)
├── README.md
├── main.py              ← Streamlit UI (2 вкладки)
├── core.py              ← Gemini API: ембединги + генерація
├── pdf_loader.py        ← читання PDF, статистика зображень
├── vector_store.py      ← numpy cosine similarity пошук
├── schemas.py           ← Pydantic моделі
└── tests/
    └── test_core.py     ← pytest тести
```

## Архітектура

```
PDF-файл
   │
   ▼
pdf_loader.py          → chunks (DocumentChunk) + PDFStats
   │
   ▼ (для кожного chunk)
core.get_embedding()   → 768-вимірний вектор (Gemini Embedding API)
   │
   ▼
vector_store.add()     → numpy матриця (N × 768)

─────────── При запиті ───────────

Питання користувача
   │
   ▼
core.get_embedding()         → вектор запиту
   │
   ▼
vector_store.search()        → cosine similarity → top-k chunks
   │
   ▼
core.ask_gemini()            → Gemini 2.0 Flash + контекст
   │
   ▼
RAGResponse (Pydantic)       → answer, confidence, pages, follow_up
   │
   ▼
Streamlit UI
```

## Параметри моделі

| Параметр | Значення | Обґрунтування |
|----------|----------|---------------|
| `model` | `gemini-2.0-flash` | Оптимальний баланс швидкості та якості для Free Tier |
| `embedding model` | `gemini-embedding-001` | Стабільна GA-версія, 100+ мов, 768-dim вектори |
| `temperature` | `0.1` | Пошук у документах вимагає точності, не творчості |
| `top_p` | `0.85` | Звужує розподіл імовірностей, відсікає маловірогідні токени |
| `output_dimensionality` | `768` | Баланс між якістю та розміром індексу |

## Обробка помилок

| Ситуація | Реакція системи |
|----------|-----------------|
| `ResourceExhausted` (429) | Повідомлення з проханням зачекати хвилину |
| `InvalidArgument` (400) | Підказка перевірити `.env` файл |
| Сервіс недоступний (503) | Повідомлення спробувати пізніше |
| Сканований PDF (без тексту) | Попередження у UI |
| Зображення в PDF | Підрахунок та відображення у UI |
| Питання < 3 символи | Валідація через Pydantic `SearchQuery` |
