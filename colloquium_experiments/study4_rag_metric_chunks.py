# %% [markdown]
# # Дослідження 4 (ЛР7). Варіант А — метрика L2 замість косинуса; варіант Б — конфігурації C (800/400) і D (2000/200)
# `rag_engine.py` — модуль ЛР7 без змін; `rag_engine_l2.py` — та сама копія **без** `collection_metadata={"hnsw:space": "cosine"}`.

# %%
import os, time, urllib.request, difflib
import numpy as np
import rag_engine as RC          # ЛР7: cosine
import rag_engine_l2 as RL       # колоквіум: L2 (за замовчуванням Chroma)

PDF = RC.DEFAULT_PDF
URLS = ["https://efund.cnu.edu.ua/wp-content/uploads/sites/24/2023/09/polozhennia-pro-orhanizatsiiu-osvitnoho-protsesu-ta-rozrobku-osnovnykh-dokumentiv-z-orhanizatsii-osvitnoho-protsesu.pdf",
        "https://efund.pnu.edu.ua/wp-content/uploads/sites/172/2023/09/polozhennia-pro-orhanizatsiiu-osvitnoho-protsesu-ta-rozrobku-osnovnykh-dokumentiv-z-orhanizatsii-osvitnoho-protsesu.pdf"]
for url in URLS:
    if os.path.exists(PDF):
        break
    try:
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
        if data[:4] == b"%PDF":
            open(PDF, "wb").write(data)
    except Exception as e:
        print("[!]", url, e)
try:
    from google.colab import userdata
    KEY = userdata.get("groq-api-key")
except ImportError:
    KEY = os.environ.get("GROQ_API_KEY")

raw_docs = RC.load_and_preprocess_pdf(PDF)
chunks_b = RC.split_documents(raw_docs, 800, 150)          # робоча конфігурація B, як у ЛР7
print(f"[+] {PDF}: {len(raw_docs)} сторінок, конфігурація B → {len(chunks_b)} чанків")

# %% [markdown]
# ## Варіант А: cosine (до) vs L2 (після), In-Domain запит

# %%
db_cos = RC.init_vector_store(chunks_b, force_reload=True)
db_l2 = RL.init_vector_store(chunks_b, force_reload=True)
print("метрика колекції ЛР7:", db_cos._collection.metadata, "| колекції без metadata:", db_l2._collection.metadata)

def top(db, q, k=5):
    return db.similarity_search_with_score(q, k=k)

Q_IN, Q_OUT = RC.IN_DOMAIN_QUERY, RC.OUT_OF_DOMAIN_QUERY
print(f"\nЗапит: {Q_IN}\n")
res = {}
for title, db in [("cosine (rag_engine.py)", db_cos), ("L2 (rag_engine_l2.py)", db_l2)]:
    res[title] = top(db, Q_IN)
    print(f"--- {title} ---\n{'rank':<5}{'стор.':<6}{'distance':>9}{'1 − distance':>14}")
    for i, (doc, d) in enumerate(res[title], 1):
        print(f"{i:<5}{doc.metadata['page'] + 1:<6}{d:>9.4f}{1 - d:>14.4f}")

# %%
# Перевірка формули для нормалізованих векторів: ‖q − d‖² = 2 − 2·cos(q, d)
emb = RC.get_embedding_model()
q = np.array(emb.embed_query(Q_IN))
doc1, d_l2 = res["L2 (rag_engine_l2.py)"][0]
v = np.array(emb.embed_documents([doc1.page_content])[0])
cos = float(q @ v)
print(f"‖q‖ = {np.linalg.norm(q):.4f}, ‖d‖ = {np.linalg.norm(v):.4f}  (normalize_embeddings=True)")
print(f"cos(q, d_top1)        = {cos:.4f}  → cosine distance = 1 − cos = {1 - cos:.4f}")
print(f"‖q − d‖² (numpy)      = {float(((q - v) ** 2).sum()):.4f}")
print(f"2 − 2·cos             = 2 − 2·{cos:.4f} = {2 - 2 * cos:.4f}")
print(f"distance від Chroma L2 = {d_l2:.4f} → «схожість» 1 − distance = {1 - d_l2:.4f} (= 2·cos − 1 = {2 * cos - 1:.4f})")

print(f"\nOut-of-Domain: {Q_OUT}")
for title, db in [("cosine", db_cos), ("L2", db_l2)]:
    d = top(db, Q_OUT, 1)[0][1]
    print(f"   {title:<7} top-1 distance = {d:.4f} → 1 − distance = {1 - d:+.4f}")

# %%
# Відповідь RAG (Groq, T = 0) з обома базами: у контекст LLM потрапляють «Схожість: …» з 1 − distance
if KEY:
    for title, mod, db in [("cosine", RC, db_cos), ("L2", RL, db_l2)]:
        answer, docs = mod.generate_rag_answer(db, Q_IN, KEY)
        print(f"=== {title}: схожості в контексті:", [round(1 - d, 2) for _, d in docs])
        print(answer[:600], "\n")
        time.sleep(5)

# %% [markdown]
# ## Варіант Б: конфігурації C (800/400) і D (2000/200) без дедуплікації / MMR (B — еталон для порівняння)

# %%
tok = emb._client.tokenizer if hasattr(emb, "_client") else emb.client.tokenizer
MAXLEN = (emb._client if hasattr(emb, "_client") else emb.client).max_seq_length

def overlap(a, b):
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size / min(len(a), len(b))

rows = []
for name, size, ov in [("B 800/150", 800, 150), ("C 800/400", 800, 400), ("D 2000/200", 2000, 200)]:
    chunks = RC.split_documents(raw_docs, size, ov)
    rr = RC.redundancy_ratio(chunks, raw_docs)
    db = RC.Chroma.from_documents(chunks, emb, collection_name=f"colq_{size}_{ov}",
                                  collection_metadata={"hnsw:space": "cosine"})
    hits = db.similarity_search_with_score(Q_IN, k=5)          # «сирий» top-5 без retrieve_unique і без MMR
    texts = [h.page_content for h, _ in hits]
    pairs = [(i, j, overlap(texts[i], texts[j])) for i in range(5) for j in range(i + 1, 5)]
    dup = [(i + 1, j + 1, round(o, 2)) for i, j, o in pairs if o >= 0.25]
    ntok = len(tok(texts[0])["input_ids"])
    rows.append({"config": name, "N": len(chunks), "RR": round(rr, 1), "top1": round(1 - hits[0][1], 3),
                 "avg5": round(float(np.mean([1 - d for _, d in hits])), 3),
                 "pages": [h.metadata["page"] + 1 for h, _ in hits], "near_dup_pairs": dup,
                 "top1_tokens": ntok, "top1_chars": len(texts[0])})
    print(f"\n=== {name}: N = {len(chunks)}, RR = {rr:.1f} % ===")
    for i, (h, d) in enumerate(hits, 1):
        print(f"  {i}. стор. {h.metadata['page'] + 1:<3} sim = {1 - d:.3f} | {' '.join(h.page_content.split())[:80]}…")
    print(f"  пари-майже-дублікати (спільний фрагмент ≥ 25 % коротшого чанка): {dup}")
    print(f"  top-1: {len(texts[0])} символів = {ntok} токенів; MiniLM читає лише {MAXLEN} → "
          f"{max(0, ntok - MAXLEN) / ntok:.0%} тексту не потрапляє у вектор")
    db.delete_collection()

print(f"\n{'Конфіг.':<12}{'N':>5}{'RR, %':>7}{'top-1':>7}{'avg-5':>7}  стор. top-5        дублікати  токенів top-1")
for r in rows:
    print(f"{r['config']:<12}{r['N']:>5}{r['RR']:>7}{r['top1']:>7}{r['avg5']:>7}  {str(r['pages']):<19}{len(r['near_dup_pairs']):>4}{r['top1_tokens']:>14}")
import json
json.dump(rows, open("results/study4_rag.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %%
# Варіант Б, деталізація: top-10 без дедуплікації — майже-дублікати і ранг чанка з відповіддю («талон №3», стор. 26)
for name, size, ov in [("B 800/150", 800, 150), ("C 800/400", 800, 400), ("D 2000/200", 2000, 200)]:
    chunks = RC.split_documents(raw_docs, size, ov)
    db = RC.Chroma.from_documents(chunks, emb, collection_name=f"colq10_{size}_{ov}",
                                  collection_metadata={"hnsw:space": "cosine"})
    hits = db.similarity_search_with_score(Q_IN, k=10)
    texts = [h.page_content for h, _ in hits]
    dup = [(i + 1, j + 1, round(overlap(texts[i], texts[j]), 2)) for i in range(10) for j in range(i + 1, 10)
           if overlap(texts[i], texts[j]) >= 0.25]
    ans = [i + 1 for i, tx in enumerate(texts) if "талон" in tx]
    print(f"{name}: чанків з «талон» у top-10 на позиціях {ans} (sim = {[round(1 - hits[i - 1][1], 3) for i in ans]}); "
          f"пари-дублікати ≥ 25 %: {dup}")
    db.delete_collection()
