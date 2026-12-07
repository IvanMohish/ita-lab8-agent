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
| `results/` | JSON-результати прогону в Colab |

Ключ Groq береться з Colab Secrets (`groq-api-key`), у коді його немає.
