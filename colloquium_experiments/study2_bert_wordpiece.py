# %% [markdown]
# # Дослідження 2 (ЛР5). BERT на чистому та деградованому OCR-тексті: WordPiece, ΔScore, Class Drift
# Фокус варіанта 10 — персони (PER). Сутність: відправник **«Анастасія Вадимівна»**.
# Модель ЛР5: `Babelscape/wikineural-multilingual-ner`, той самий препроцесинг (`lab5_preprocess.py`).

# %%
import os, re, json, difflib, urllib.request
import torch
from transformers import pipeline, AutoTokenizer
from lab5_preprocess import preprocess_ocr_text

REPO5 = "https://raw.githubusercontent.com/IvanMohish/IvanMohish-ita-lab5-nlp/main/data/"
FILES = {"clean": "ocr_result_clean.txt", "N2": "ocr_result_degraded_N2.txt",
         "N3": "ocr_result_degraded_N3.txt", "degraded (N5)": "ocr_result_degraded.txt"}
for fn in FILES.values():
    if not os.path.exists(fn):
        urllib.request.urlretrieve(REPO5 + fn, fn)
os.makedirs("results", exist_ok=True)

MODEL = "Babelscape/wikineural-multilingual-ner"
FOCUS = "Анастасія Вадимівна"
DEVICE = 0 if torch.cuda.is_available() else -1
ner = pipeline("ner", model=MODEL, aggregation_strategy="simple", device=DEVICE)
raw = pipeline("ner", model=MODEL, aggregation_strategy="none", device=DEVICE)
tok = AutoTokenizer.from_pretrained(MODEL)

def run_ner(pipe, text, max_chars=350):
    """Як у ЛР5: NER по фрагментах із цілих рядків (≤ 512 токенів)."""
    ents, chunk = [], []
    def flush():
        if chunk:
            ents.extend(dict(e, score=float(e["score"])) for e in pipe("\n".join(chunk)))
    for line in text.split("\n"):
        if chunk and len("\n".join(chunk)) + 1 + len(line) > max_chars:
            flush(); chunk.clear()
        chunk.append(line)
    flush()
    return ents

# %%
sim = lambda a, b: difflib.SequenceMatcher(None, a.casefold(), b.casefold()).ratio()
rows = []
for key, fn in FILES.items():
    text = preprocess_ocr_text(open(fn, encoding="utf-8").read())[0]
    line = max(text.split("\n"), key=lambda l: sim(l, FOCUS))          # як OCR «прочитав» сутність
    ents = run_ner(ner, text)
    best = max(ents, key=lambda e: sim(e["word"], FOCUS), default=None)
    found = best is not None and sim(best["word"], FOCUS) >= 0.5
    rows.append({"file": fn, "key": key, "ocr_line": line, "line_sim": round(sim(line, FOCUS), 2),
                 "entity": best["word"] if found else None, "class": best["entity_group"] if found else None,
                 "score": round(best["score"], 4) if found else None, "n_entities": len(ents),
                 "tokens": tok.tokenize(line)})

clean_score = rows[0]["score"]
print(f"Сутність-фокус: «{FOCUS}» (PER, відправник) | модель: {MODEL}")
print("Файли:", ", ".join(f"{k} = {v}" for k, v in FILES.items()), "\n")
print(f"{'текст':<14}{'рядок OCR':<22}{'сутність NER':<22}{'клас':<5}{'score':>6}{'ΔScore':>8}  Drift")
for r in rows:
    d = "—" if r["score"] is None else f"{r['score'] - clean_score:+.3f}"
    drift = "—" if r["class"] is None else ("так" if r["class"] != rows[0]["class"] else "ні")
    r["delta"] = None if r["score"] is None else round(r["score"] - clean_score, 4)
    sc = "—" if r["score"] is None else f"{r['score']:.3f}"
    print(f"{r['key']:<14}{r['ocr_line'][:20]:<22}{str(r['entity'] or '— (втрачено)')[:20]:<22}{str(r['class'] or '—'):<5}"
          f"{sc:>6}{d:>8}  {drift}")
for r in rows[1:]:
    if r["score"] is not None:
        print(f"{r['key']}: ΔScore = score_noisy − score_clean = {r['score']:.3f} − {clean_score:.3f} = {r['delta']:+.3f}")
    else:
        print(f"{r['key']}: сутність втрачено → у PR рахується як 0 (E_clean ∩ E_noisy = ∅); сутностей у тексті: {r['n_entities']}")

# %%
# WordPiece: розбиття рядка на сабтокени (## — продовження слова)
for r in rows:
    print(f"{r['key']:<14} «{r['ocr_line']}» → {len(r['tokens'])} токенів")
    print(" " * 15, r["tokens"])

# %%
# Сирі сабтокени з тегами B-/I- і score: агрегована оцінка сутності = середнє score її сабтокенів
for r in rows[:2]:
    toks = [t for t in raw(r["ocr_line"])]
    print(f"\n{r['key']}: «{r['ocr_line']}»")
    for t in toks:
        print(f"   {t['word']:<10}{t['entity']:<8}{float(t['score']):.3f}")
    per = [float(t["score"]) for t in toks if t["entity"].endswith("PER")]
    if per:
        print(f"   score(PER) = ({' + '.join(f'{s:.3f}' for s in per)}) / {len(per)} = {sum(per) / len(per):.3f}")
    r["subtokens"] = [(t["word"], t["entity"], round(float(t["score"]), 4)) for t in toks]

json.dump(rows, open("results/study2_bert.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
