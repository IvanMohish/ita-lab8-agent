# %% [markdown]
# # Дослідження 3 (ЛР6). Екстракція у схему Pydantic при T = 1.0 і T = 0.0
# 5 запусків на кожну температуру. Усе, крім температури, — як у ЛР6: та сама схема `ExtractedWaybill`, system prompt + few-shot, `response_format=json_object`,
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

def call(T):
    """Той самий запит, що й ask() у ЛР6, але повертає ще finish_reason і кількість вихідних токенів."""
    kw = dict(model=L.MODEL, temperature=T, messages=messages, max_tokens=1000,
              response_format={"type": "json_object"}, reasoning_effort="none")
    for attempt in range(8):
        try:
            r = L.client_groq.chat.completions.create(**kw)
            return r.choices[0].message.content, r.choices[0].finish_reason, r.usage.completion_tokens
        except Exception as e:
            if "rate_limit" in str(e) and attempt < 7:
                time.sleep(30); continue
            raise

def run(T):
    """Один виклик: сирий рядок → json.loads → Pydantic → точність полів відносно еталона TRUTH."""
    try:
        raw, fin, ntok = call(T)
    except Exception as e:                       # Groq відхиляє відповідь, яка не розбирається як JSON (400)
        fg = (getattr(e, "body", None) or {}).get("error", {}).get("failed_generation", "") or ""
        try:
            json.loads(fg); why = "?"
        except Exception as je:
            why = f"{type(je).__name__}: {str(je)[:60]}"
        return {"T": T, "stage": "API 400", "error": f"json_validate_failed; failed_generation {len(fg)} симв., {why}",
                "raw": None, "failed_generation": fg}
    try:
        d = L.ExtractedWaybill.model_validate_json(raw)
    except Exception as e:
        return {"T": T, "stage": "Pydantic", "error": str(e).splitlines()[0][:120], "raw": raw, "tokens": ntok}
    pred = d.model_dump()
    sc = {k: L.score(pred.get(k), v) for k, v in L.TRUTH.items()}
    return {"T": T, "stage": "OK", "raw": raw, "data": pred, "fields": sc, "tokens": ntok, "finish": fin,
            "acc": sum(sc.values()) / len(sc), "valid": L.validate(d)["is_valid"]}

N_RUNS = 5
runs = [run(1.0) for _ in range(N_RUNS)] + [run(0.0) for _ in range(N_RUNS)]

print(f"Модель: {L.MODEL} | поля еталона: {len(L.TRUTH)} | запусків на кожну T: {N_RUNS}\n")
print(f"{'#':<3}{'T':<5}{'етап':<9}{'токенів':>8}  {'точність полів':<18}{'validate':<9}помилка")
for i, r in enumerate(runs, 1):
    acc = f"{sum(r['fields'].values()):.1f}/14 = {r['acc']:.1%}" if r["stage"] == "OK" else "—"
    print(f"{i:<3}{r['T']:<5}{r['stage']:<9}{str(r.get('tokens', '—')):>8}  {acc:<18}{str(r.get('valid', '—')):<9}{r.get('error', '')}")
for T in (1.0, 0.0):
    rs = [r for r in runs if r["T"] == T]; ok_ = [r for r in rs if r["stage"] == "OK"]
    print(f"T = {T}: валідний JSON + Pydantic {len(ok_)}/{len(rs)}; середня точність успішних "
          f"{(sum(r['acc'] for r in ok_) / len(ok_)) if ok_ else 0:.1%}; різних JSON серед успішних: {len({r['raw'] for r in ok_})}")

# %%
# Діагностика: ті самі запити БЕЗ response_format — видно сирий вихід моделі, finish_reason і хвіст тексту
def call_plain(T):
    kw = dict(model=L.MODEL, temperature=T, messages=messages, max_tokens=1000, reasoning_effort="none")
    for attempt in range(8):
        try:
            r = L.client_groq.chat.completions.create(**kw)
            return r.choices[0].message.content or "", r.choices[0].finish_reason, r.usage.completion_tokens
        except Exception as e:
            if "rate_limit" in str(e) and attempt < 7:
                time.sleep(30); continue
            raise

def loops(text, n=40):
    """Чи повторюється останній фрагмент ≥ 3 рази (ознака зациклення greedy-декодування)."""
    tail = text[-n:]
    return len(text) > 3 * n and text.count(tail) >= 3

plain = []
print(f"{'T':<5}{'finish':<8}{'токенів':>8}  {'json.loads':<11}{'Pydantic':<9}{'цикл':<6}останні 45 символів")
for T in (1.0, 1.0, 1.0, 0.0, 0.0, 0.0):
    txt, fin, ntok = call_plain(T)
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip())
    try:
        json.loads(body); jl = "OK"
    except Exception as e:
        jl = type(e).__name__[:10]
    try:
        L.ExtractedWaybill.model_validate_json(body); pv = "OK"
    except Exception:
        pv = "помилка"
    plain.append({"T": T, "finish": fin, "tokens": ntok, "json": jl, "pydantic": pv, "loop": loops(txt), "text": txt})
    print(f"{T:<5}{fin:<8}{ntok:>8}  {jl:<11}{pv:<9}{str(loops(txt)):<6}{txt[-45:]!r}")
json.dump(plain, open("results/study3_plain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %%
# Контроль: та сама схема і промпт на моделі без ліміту 1000 вихідних токенів (Groq openai/gpt-oss-120b, max_tokens = 4000),
# щоб відокремити вплив температури від обрізання відповіді (finish_reason = length)
def call_oss(T):
    kw = dict(model="openai/gpt-oss-120b", temperature=T, messages=messages, max_tokens=4000,
              response_format={"type": "json_object"}, reasoning_effort="low")
    for attempt in range(8):
        try:
            r = L.client_groq.chat.completions.create(**kw)
            return r.choices[0].message.content or "", r.choices[0].finish_reason, r.usage.completion_tokens
        except Exception as e:
            if "rate_limit" in str(e) and attempt < 7:
                time.sleep(30); continue
            raise

oss = []
for T in [1.0] * 5 + [0.0] * 5:
    rec = {"T": T}
    try:
        raw, fin, ntok = call_oss(T); rec.update(finish=fin, tokens=ntok, raw=raw)
        d = L.ExtractedWaybill.model_validate_json(raw)
        sc = {k: L.score(d.model_dump().get(k), v) for k, v in L.TRUTH.items()}
        rec.update(stage="OK", fields=sc, acc=sum(sc.values()) / len(sc), data=d.model_dump())
    except Exception as e:
        rec.update(stage="помилка", error=str(e).splitlines()[0][:90])
    oss.append(rec)
print(f"{'#':<3}{'T':<5}{'етап':<9}{'finish':<8}{'токенів':>8}  точність полів")
for i, r in enumerate(oss, 1):
    acc = f"{sum(r['fields'].values()):.1f}/14 = {r['acc']:.1%}" if r["stage"] == "OK" else r.get("error", "")
    print(f"{i:<3}{r['T']:<5}{r['stage']:<9}{str(r.get('finish', '—')):<8}{str(r.get('tokens', '—')):>8}  {acc}")
for T in (1.0, 0.0):
    ok_ = [r for r in oss if r["T"] == T and r["stage"] == "OK"]
    accs = [r["acc"] for r in ok_]
    vary = [k for k in L.TRUTH if len({json.dumps(r["data"].get(k), ensure_ascii=False) for r in ok_}) > 1]
    print(f"T = {T}: валідних {len(ok_)}/5; точність min/сер./max = {min(accs, default=0):.1%} / "
          f"{(sum(accs) / len(accs)) if accs else 0:.1%} / {max(accs, default=0):.1%}; різних JSON: {len({r['raw'] for r in ok_})}; "
          f"поля, що змінюються між запусками: {vary}")
json.dump(oss, open("results/study3_gpt_oss.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %%
# Поля, значення яких відрізняються між запусками (нестабільність) і від еталона
ok = [r for r in runs if r["stage"] == "OK"]
print(f"{'поле':<15}{'еталон':<17}" + "".join(f"T={r['T']}#{i + 1:<5}" for i, r in enumerate(runs) if r["stage"] == "OK"))
for k, v in L.TRUTH.items():
    vals = [r["data"].get(k) for r in ok]
    if len({json.dumps(x, ensure_ascii=False) for x in vals}) > 1 or any(r["fields"][k] < 1 for r in ok):
        print(f"{k:<15}{str(v)[:16]:<17}" + "".join(f"{str(x)[:9]:<10}" for x in vals))

# %%
# Softmax із температурою: p_i = exp(z_i / T) / Σ_j exp(z_j / T)
# Ілюстративні логіти для наступного токена після '"total_amount": ' (кандидати з OCR-тексту накладної)
cand = {"90": 4.0, "200": 2.6, "900": 1.9, "null": 1.2}
for T in (1.0, 0.5, 0.1):
    ex = {k: math.exp(z / T) for k, z in cand.items()}; s = sum(ex.values())
    print(f"T = {T}: " + ", ".join(f"p({k}) = {v / s:.3f}" for k, v in ex.items()))
print("T → 0: p(argmax) → 1, решта → 0 (greedy decoding)")

json.dump(runs, open("results/study3_temperature.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
