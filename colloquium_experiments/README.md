# Колоквіум ІТА — `colloquium_experiments`

Могіш Іван Васильович, ІСТ-41, варіант 10. Модифіковані скрипти етапу 2 (ЛР4–ЛР7). Виконувались у Google Colab
(`Colloquium_Mohish.ipynb` збирається з `study*.py` командою `python make_notebook.py`).

| Файл | Дослідження |
|---|---|
| `study1_ocr_cer_wer.py` | ЛР4: GaussianBlur k = 21 → Confidence < 0.4; поріг 0.75; CER/WER |
| `study2_bert_wordpiece.py` | ЛР5: BERT clean vs degraded, WordPiece `##`, ΔScore, Class Drift |
| `study3_llm_temperature.py` | ЛР6: схема Pydantic при T = 1.0 і T = 0.0 |
| `study4_rag_metric_chunks.py` | ЛР7: варіант А (L2) і варіант Б (конфігурації C, D) |
| `rag_engine_l2.py` | копія `rag_engine.py` ЛР7 без `collection_metadata={"hnsw:space": "cosine"}` |
| `lab5_preprocess.py`, `lab6_contract.py` | незмінний код ЛР5 (препроцесинг) і ЛР6 (схема, промпт, еталон) |
| `screenshots/` | скриншоти виводу Colab (до/після) і блок-схема конвеєра (`pipeline.png`, джерело `pipeline2.dot`) |
| `report/` | технічний звіт колоквіуму (DOCX, PDF) і генератор звіту |

Ключ Groq береться з Colab Secrets (`groq-api-key`), у коді його немає.

Ключові результати: GaussianBlur k = 21 → Confidence 0.665 → 0.357, CER 0.087 → 0.217, WER 0.25 → 1.00; ΔScore PER = −0.146 (N2), сутність втрачено на N3/N5; gpt-oss-120b: T = 1.0 → 5 різних JSON з 5, T = 0.0 → 3; L2 замість cosine: схожість top-1 0.7817 → 0.5635 = 2·cos − 1; D 2000/200: top-1 280 токенів > 128, чанк із відповіддю випадає з top-10.
