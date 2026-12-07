"""Генератор Notebook для Google Colab (ЛР8). Модулі вбудовуються через %%writefile."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT / "agent_engine.py").exists():
    ROOT = ROOT.parent
PDF_URL = ("https://efund.cnu.edu.ua/wp-content/uploads/sites/24/2023/09/polozhennia-pro-orhanizatsiiu-osvitnoho-"
           "protsesu-ta-rozrobku-osnovnykh-dokumentiv-z-orhanizatsii-osvitnoho-protsesu.pdf")
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Лабораторна робота № 8. Автономний AI-агент: Function Calling, ReAct, HITL та FinOps
**Могіш Іван Васильович, ІСТ-41, варіант 10** — ліквідація академічної заборгованості.

Комплексний запит варіанта: *Знайти регламентну кількість спроб перескладання іспиту комісії та обчислити дату останнього дня сесії, якщо додатковий тиждень починається 15 числа і триває 10 робочих днів.*

Як і ЛР7, проєкт виконується в Colab: модулі записуються у файли (`%%writefile`) і запускаються як програми; ключ Groq — у `.env` з Colab Secrets; Streamlit публікується через тунель Cloudflare.
""")

md("## Крок 1. Середовище, `.env` і векторна база ЛР7 (`./chroma_db_storage`)")
code("""
!pip install -q langchain langchain-core langgraph langchain-groq langchain-community langchain-huggingface chromadb sentence-transformers requests python-dotenv streamlit pypdf
import importlib.metadata as md_
for p in ["langchain", "langchain-core", "langgraph", "langchain-groq", "langchain-community", "langchain-huggingface",
          "chromadb", "requests", "python-dotenv", "streamlit"]:
    print(f"{p:24s} {md_.version(p)}")
""")
code(f"""
import os, urllib.request, subprocess
from google.colab import userdata
key = userdata.get("groq-api-key")
open(".env", "w").write(f"GROQ_API_KEY={{key}}\\n")
open(".gitignore", "w").write(".env\\nchroma_db_storage/\\n__pycache__/\\n")
print("[+] .env створено, ключ:", key[:4] + "*" * 8)

# Артефакт ЛР7: модуль rag_engine.py і та сама база (Положення, конфігурація B 800/150)
if not os.path.exists("lab7"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/IvanMohish/ita-lab7-rag", "lab7"], check=True)
PDF = "polozhennia_osvitnii_protses.pdf"
if not os.path.exists(PDF):
    req = urllib.request.Request("{PDF_URL}", headers={{"User-Agent": "Mozilla/5.0"}})
    open(PDF, "wb").write(urllib.request.urlopen(req, timeout=60).read())
import sys; sys.path.insert(0, "lab7")
import rag_engine as lab7
docs = lab7.load_and_preprocess_pdf(PDF)
db = lab7.init_vector_store(lab7.split_documents(docs, 800, 150), force_reload=True)
""")

md("### Доступні моделі Groq (Model Routing: Frontier vs SLM)")
code("""
from groq import Groq
available = sorted(m.id for m in Groq(api_key=key).models.list().data)
print("Моделі Groq:", available)
FRONTIER = "llama-3.3-70b-versatile" if "llama-3.3-70b-versatile" in available else "openai/gpt-oss-120b"
SLM = "llama-3.1-8b-instant" if "llama-3.1-8b-instant" in available else "openai/gpt-oss-20b"
open(".env", "a").write(f"LAB8_MODELS={FRONTIER},{SLM}\\n")
print("Frontier:", FRONTIER, "| SLM:", SLM)
""")

md("## Крок 2. Інструменти та ядро агента — `agent_engine.py`")
code("%%writefile agent_engine.py\n" + (ROOT / "agent_engine.py").read_text(encoding="utf-8"))
md("## Крок 3. Вебінтерфейс і FinOps-телеметрія — `app.py`")
code("%%writefile app.py\n" + (ROOT / "app.py").read_text(encoding="utf-8"))
md("## Скрипт FinOps-аудиту п'яти сценаріїв — `run_scenarios.py`")
code("%%writefile run_scenarios.py\n" + (ROOT / "run_scenarios.py").read_text(encoding="utf-8"))

md("### Перевірка інструментів окремо (без LLM)")
code("""
import importlib, agent_engine as eng
importlib.reload(eng)
print(eng.safe_calculator.invoke({"expression": "15 + 10 + 2 * 2 - 1"}))
print(eng.safe_calculator.invoke({"expression": "__import__('os').system('ls')"}))
print(eng.get_live_currency_rate.invoke({"currency_code": "USD"}))
print(eng.get_live_currency_rate.invoke({"currency_code": "USD", "simulate_failure": True}))
print(eng.search_academic_regulations.invoke({"query": "повторне складання екзамену комісії"})[:700])
""")

md("## Крок 4. Експеримент: FinOps-аудит (табл. 8.2) з потоковим трасуванням графа")
code("!python run_scenarios.py $FRONTIER $SLM")
code("""
import pandas as pd, json
df = pd.read_csv("results/finops_audit.csv")
display(df)
print(json.dumps(json.load(open("requests_registry.json", encoding="utf-8")), ensure_ascii=False, indent=2))
""")

md("### Прогноз місячного бюджету (10 000 запитів / місяць)")
code("""
N = 10_000
budget = df[["Сценарій", "Модель", "C_total, $"]].copy()
budget["$ / 10 000 запитів"] = (budget["C_total, $"] * N).round(2)
display(budget)
""")

md("## Крок 4 (UI). Запуск Streamlit і публікація через тунель")
code("""
import subprocess, time, re, os
if not os.path.exists("cloudflared"):
    !wget -q -O cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x cloudflared
st_proc = subprocess.Popen(["streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true",
                            "--browser.gatherUsageStats", "false"], stdout=open("streamlit.log", "w"), stderr=subprocess.STDOUT)
cf_proc = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:8501", "--no-autoupdate"],
                           stdout=open("cloudflared.log", "w"), stderr=subprocess.STDOUT)
url = None
for attempt in range(3):                      # quick tunnel інколи відповідає 429 — повтор з паузою
    if attempt:
        time.sleep(15)
        cf_proc = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:8501", "--no-autoupdate"],
                                   stdout=open("cloudflared.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(40):
        time.sleep(1)
        m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("cloudflared.log").read())
        if m:
            url = m.group(0); break
    if url:
        break
print(">>> Публічна адреса застосунку:", url)
""")

md("### Вміст файлів результатів")
code("""
for f in ["results/finops_audit.csv", "results/scenarios_log.txt", "requests_registry.json"]:
    print(f"===== {f}"); print(open(f, encoding="utf-8-sig").read())
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
(ROOT / "Lab8_Agent_Mohish.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("cells:", len(cells))
