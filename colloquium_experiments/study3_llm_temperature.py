# %% [markdown]
# # Дослідження 3 (ЛР6). Екстракція у схему Pydantic при T = 1.0 і T = 0.0
# Усе, крім температури, — як у ЛР6: та сама схема `ExtractedWaybill`, system prompt + few-shot, `response_format=json_object`,
# модель Groq `qwen/qwen3.8-27b`, вхід — OCR накладної N = 3 (ЛР4) + сутності BERT (ЛР5).

# %%
import os, json, re, time, urllib.request, math
from openai import OpenAI
import lab6_contract as L

try:                                    # ключ лише з Colab Secrets / змінної середовища, у коді його немає
    from google.colab import userdata
    KEY = userdata.get("groq-api-key")
except ImportError:
    KEY = os.environ["GROQ_API_KEY"]
L.client_groq = OpenAI(api_key=KEY.strip(), base_url="https://api.groq.com/openai/v1")
L.MODEL = "qwen/qwen3.8-27b"

REPO6 = "https://raw.githubusercontent.com/IvanMohish/ita-lab6-llm/main/data/"
for fn in ["ocr_result_noisy.txt", "ner_extracted.json"]:
    if not os.path.exists(fn):
        urllib.request.urlretrieve(REPO6 + fn, fn)
ocr_text = open("ocr_result_noisy.txt", encoding="utf-8").read().strip()
bert = json.load(open("ner_extracted.json", encoding="utf-8"))
os.makedirs("results", exist_ok=True)

messages = [{"role": "system", "content": L.system_prompt},
            {"role": "user", "content": (
                f"=== ДЖЕРЕЛО 1: Сирий текст з Лабораторної № 4 (OCR) ===\n{ocr_text}\n\n"
                f"=== ДЖЕРЕЛО 2: Сутності BERT з Лабораторної № 5 ===\n{json.dumps(bert, ensure_ascii=False)}")}]

def run(T):
    """Один виклик: сирий рядок → json.loads → Pydantic → точність полів відносно еталона TRUTH."""
    try:
        raw = L.ask(messages, temperature=T, json_mode=True)
    except Exception as e:                                     # Groq сам відхиляє невалідний JSON (400)
        return {"T": T, "stage": "API", "error": str(e)[:160], "raw": None}
    try:
        json.loads(raw)
    except Exception as e:
        return {"T": T, "stage": "json.loads", "error": f"{type(e).__name__}: {e}"[:160], "raw": raw}
    try:
        d = L.ExtractedWaybill.model_validate_json(raw)
    except Exception as e:
        return {"T": T, "stage": "Pydantic", "error": str(e).splitlines()[0][:160], "raw": raw}
    pred = d.model_dump()
    sc = {k: L.score(pred.get(k), v) for k, v in L.TRUTH.items()}
    return {"T": T, "stage": "OK", "raw": raw, "data": pred, "fields": sc,
            "acc": sum(sc.values()) / len(sc), "valid": L.validate(d)["is_valid"]}

runs = [run(1.0) for _ in range(3)] + [run(0.0) for _ in range(2)]

print(f"Модель: {L.MODEL} | поля еталона: {len(L.TRUTH)}\n")
print(f"{'#':<3}{'T':<5}{'етап':<12}{'точність полів':<20}{'validate()':<11}помилка")
for i, r in enumerate(runs, 1):
    acc = f"{sum(r['fields'].values()):.1f}/{len(r['fields'])} = {r['acc']:.1%}" if r["stage"] == "OK" else "—"
    print(f"{i:<3}{r['T']:<5}{r['stage']:<12}{acc:<20}{str(r.get('valid', '—')):<11}{r.get('error', '')}")

# %%
# Поля, значення яких відрізняються між запусками (нестабільність) і від еталона
ok = [r for r in runs if r["stage"] == "OK"]
print(f"{'поле':<16}{'еталон':<24}" + "".join(f"T={r['T']} #{i + 1:<6}" for i, r in enumerate(runs) if r["stage"] == "OK"))
for k, v in L.TRUTH.items():
    vals = [r["data"].get(k) for r in ok]
    if len({json.dumps(x, ensure_ascii=False) for x in vals}) > 1 or any(r["fields"][k] < 1 for r in ok):
        print(f"{k:<16}{str(v)[:22]:<24}" + "".join(f"{str(x)[:12]:<13}" for x in vals))
print("\nT = 0.0: два запуски дали ідентичний JSON:", runs[3]["raw"] == runs[4]["raw"])
print("T = 1.0: різних відповідей серед 3 запусків:", len({r["raw"] for r in runs[:3]}))

# %%
# Softmax із температурою: p_i = exp(z_i / T) / Σ_j exp(z_j / T)
# Ілюстративні логіти для наступного токена після '"total_amount": ' (кандидати з OCR-тексту накладної)
cand = {"90": 4.0, "200": 2.6, "900": 1.9, "null": 1.2}
for T in (1.0, 0.5, 0.1):
    ex = {k: math.exp(z / T) for k, z in cand.items()}; s = sum(ex.values())
    print(f"T = {T}: " + ", ".join(f"p({k}) = {v / s:.3f}" for k, v in ex.items()))
print("T → 0: p(argmax) → 1, решта → 0 (greedy decoding)")

json.dump(runs, open("results/study3_temperature.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
