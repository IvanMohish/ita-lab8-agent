"""Збирає Colloquium_Mohish.ipynb зі скриптів study1…study4 (формат «# %%»: кожен блок — окрема комірка Colab)."""
import json, re
from pathlib import Path

ROOT = Path(__file__).parent
RAW = "https://raw.githubusercontent.com/IvanMohish/ita-lab8-agent/main/colloquium_experiments/"
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})

md("""# Колоквіум ІТА — етап 2: експериментальні дослідження (ЛР4–ЛР7)
**Могіш Іван Васильович, ІСТ-41, варіант 10.** Кожне дослідження — модифікований скрипт із папки `colloquium_experiments/`.

| № | Лаб. | Скрипт | Що змінено |
|---|---|---|---|
| 1 | ЛР4 | `study1_ocr_cer_wer.py` | GaussianBlur k = 21, поріг 0.3 → 0.75, CER/WER |
| 2 | ЛР5 | `study2_bert_wordpiece.py` | BERT: clean vs degraded, WordPiece, ΔScore, Class Drift |
| 3 | ЛР6 | `study3_llm_temperature.py` | T = 1.0 vs T = 0.0 для схеми Pydantic |
| 4 | ЛР7 | `study4_rag_metric_chunks.py` + `rag_engine_l2.py` | L2 замість cosine; конфігурації C і D |""")
code(f"""# Середовище: бібліотеки ЛР4–ЛР7 і допоміжні модулі (код ЛР5/ЛР6/ЛР7 без змін + модифікований rag_engine_l2.py)
!pip install -q easyocr langchain-core langchain-community langchain-text-splitters langchain-huggingface chromadb sentence-transformers pypdf groq python-dotenv openai pydantic
import urllib.request
for fn in ["lab5_preprocess.py", "lab6_contract.py", "rag_engine_l2.py"]:
    urllib.request.urlretrieve("{RAW}" + fn, fn)
urllib.request.urlretrieve("https://raw.githubusercontent.com/IvanMohish/ita-lab7-rag/main/rag_engine.py", "rag_engine.py")
from google.colab import userdata
assert userdata.get("groq-api-key"), "Секрет groq-api-key не знайдено"
print("[+] Модулі завантажено, секрет groq-api-key доступний")""")

for fn in ["study1_ocr_cer_wer.py", "study2_bert_wordpiece.py", "study3_llm_temperature.py", "study4_rag_metric_chunks.py"]:
    text = (ROOT / fn).read_text(encoding="utf-8")
    for block in re.split(r"^# %%", text, flags=re.M)[1:]:
        if block.startswith(" [markdown]"):
            md("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in block.splitlines()[1:]))
        else:
            code(block.strip("\n"))

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}, "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 0}
(ROOT / "Colloquium_Mohish.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("cells:", len(cells))
