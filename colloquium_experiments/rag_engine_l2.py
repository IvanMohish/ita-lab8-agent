"""
КОЛОКВІУМ, дослідження 4, варіант А: копія rag_engine.py з ЛР7 БЕЗ collection_metadata={"hnsw:space": "cosine"}.
Схожість у generate_rag_answer() як і раніше рахується як 1.0 - distance.

Лабораторна робота № 7. Аналітичне ядро корпоративної RAG-системи.
Варіант 10: документ «Положення про організацію освітнього процесу ...» (розділ про
ліквідацію академічної заборгованості), Карпатський національний університет імені В. Стефаника.

Конвеєр: PDF -> очищення колонтитулів -> RecursiveCharacterTextSplitter -> ембеддінги MiniLM-L12-v2
-> ChromaDB (cosine) -> дедуплікація -> строгий промпт -> Groq (qwen/qwen3.8-27b, T = 0).

Запуск експерименту з фрагментацією (табл. 7.2) і створення робочої бази (конфігурація B):
    python rag_engine.py
"""
import os
import re
import sys
import time
import warnings

# Блокування технічних попереджень сторонніх пакетів
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from groq import Groq

# 1. Завантаження змінних середовища (.env -> os.environ)
load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db_l2"   # КОЛОКВІУМ: окрема база для варіанта А
DEFAULT_PDF = "polozhennia_osvitnii_protses.pdf"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "qwen/qwen3.8-27b"

# Запити варіанта 10 (табл. 7.1)
IN_DOMAIN_QUERY = "Скільки спроб надається здобувачу для ліквідації академічної заборгованості перед відрахуванням?"
OUT_OF_DOMAIN_QUERY = "Які пільги надаються студентам при купівлі авіаквитків на свята?"

REFUSAL_PHRASE = "У наданому нормативному документі інформація з цього питання відсутня."

# Повторювана шапка електронного фонду (у старих редакціях — «ПРИКАРПАТСЬКОГО», у нових — «КАРПАТСЬКОГО»)
# разом із кодом документа (напр. «02-07.47:2023») та назвою підрозділу-розробника.
HEADER_RE = re.compile(
    r"ЕЛЕКТРОННИЙ ФОНД ЛОКАЛЬНИХ НОРМАТИВНО-ПРАВОВИХ ДОКУМЕНТІВ\s+"
    r"(?:ПРИ)?КАРПАТСЬКОГО НАЦІОНАЛЬНОГО УНІВЕРСИТЕТУ\s+ІМЕНІ ВАСИЛЯ СТЕФАНИКА"
    r"(?:\s+[\d.\-:/]+(?:_\d+)?)?"
    r"(?:\s+НАВЧАЛЬНО-МЕТОДИЧНИЙ ВІДДІЛ)?"
    r"(?:\s+Редакція\s+\d+)?",
    flags=re.IGNORECASE,
)


# 2. Функції зчитування, очищення та нарізки документа
def load_and_preprocess_pdf(pdf_path: str):
    """Зчитування PDF-файлу та первинне очищення від повторюваних колонтитулів."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Файл '{pdf_path}' не знайдено!")

    loader = PyPDFLoader(pdf_path)
    raw_docs = loader.load()

    for doc in raw_docs:
        # split()/join() прибирає переноси рядків, табуляції та нерозривні пробіли (\xa0)
        text = " ".join(doc.page_content.split())
        text = HEADER_RE.sub("", text)
        doc.page_content = text.strip()

    # Порожні сторінки (наприклад, зворот титулу) не індексуємо
    return [d for d in raw_docs if d.page_content]


def split_documents(raw_docs, chunk_size: int = 800, chunk_overlap: int = 150):
    """Фрагментація очищених документів на смислові чанки."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return text_splitter.split_documents(raw_docs)


def redundancy_ratio(chunks, raw_docs) -> float:
    """RR = (сума довжин чанків - довжина очищеного тексту) / довжина очищеного тексту * 100 %."""
    clean_len = sum(len(d.page_content) for d in raw_docs)
    chunks_len = sum(len(c.page_content) for c in chunks)
    return (chunks_len - clean_len) / clean_len * 100.0


# 3. Векторна база даних ChromaDB
_EMBEDDINGS = None


def get_embedding_model():
    """Модель ембеддінгів завантажується один раз на процес (≈ 470 МБ при першому запуску)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        print("[*] Ініціалізація моделі ембеддінгів (sentence-transformers MiniLM)...")
        _EMBEDDINGS = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},  # Нормалізація векторів для точного косинуса
        )
    return _EMBEDDINGS


def init_vector_store(chunks, force_reload: bool = False):
    embedding_model = get_embedding_model()

    if os.path.exists(CHROMA_PERSIST_DIR) and not force_reload:
        print("[+] Завантаження існуючої векторної бази з диска...")
        return Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedding_model,
        )

    if os.path.exists(CHROMA_PERSIST_DIR):
        # Без цього повторна індексація ДОПИСУЄ ті самі чанки вдруге (дублікати в колекції)
        Chroma(persist_directory=CHROMA_PERSIST_DIR, embedding_function=embedding_model).delete_collection()
        print("[*] Стару колекцію видалено (переіндексація).")

    print(f"[*] Генерація ембеддінгів для {len(chunks)} фрагментів та запис у ChromaDB...")
    t0 = time.perf_counter()
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
        # КОЛОКВІУМ, варіант А: collection_metadata={"hnsw:space": "cosine"} ВИДАЛЕНО → Chroma за замовчуванням L2
    )
    print(f"[√] Базу збережено у '{CHROMA_PERSIST_DIR}' за {time.perf_counter() - t0:.1f} с.")
    print(f"[√] Записів у колекції: {vector_db._collection.count()}, "
          f"метрика: {(vector_db._collection.metadata or {}).get('hnsw:space', 'l2 (за замовчуванням Chroma)')}")
    return vector_db


# 4. Семантичний пошук, дедуплікація та детермінована генерація відповіді
def retrieve_unique(vector_db, user_query: str, top_k: int = 5):
    # 4.1. Розширений пул (k * 2) для подальшої фільтрації
    raw_results = vector_db.similarity_search_with_score(user_query, k=top_k * 2)

    # 4.2. Дедуплікація: однаковий нормалізований текст лишається один раз
    unique_docs, seen_texts = [], set()
    for doc, dist in raw_results:
        normalized_content = " ".join(doc.page_content.split())
        if normalized_content not in seen_texts:
            seen_texts.add(normalized_content)
            unique_docs.append((doc, dist))
        if len(unique_docs) == top_k:
            break
    return unique_docs, len(raw_results)


def generate_rag_answer(vector_db, user_query: str, groq_api_key: str, top_k: int = 5):
    client = Groq(api_key=groq_api_key)
    unique_docs, _ = retrieve_unique(vector_db, user_query, top_k)

    # 4.3. Контекстний блок із номерами сторінок і схожістю
    context_blocks = []
    for doc, dist in unique_docs:
        page_num = doc.metadata.get("page", 0) + 1
        sim = 1.0 - dist
        context_blocks.append(f"[Сторінка {page_num} | Схожість: {sim:.2f}]:\n{doc.page_content.strip()}")
    augmented_context = "\n\n---\n\n".join(context_blocks)

    # 4.4. Системний промпт із жорстким правилом заборони галюцинацій
    system_prompt = (
        "Ти — офіційний AI-консультант університету з питань нормативної бази.\n"
        "Твоє завдання — відповідати на запитання користувача СТРОГО на основі наданого контексту.\n\n"
        "ПРАВИЛА:\n"
        "1. Якщо в контексті НЕМАЄ прямої або непрямої відповіді, категорично заборонено вигадувати факти. "
        f"Поверни точну фразу: '{REFUSAL_PHRASE}'\n"
        "2. Якщо в контексті є відповідні положення чи правила — сформулюй їх чітко у вигляді списку "
        "і обов'язково вкажи сторінку, наприклад: (Стор. 8).\n"
        "3. Відповідай виключно українською мовою в академічно-діловому стилі."
    )
    user_prompt = (
        f"=== КОНТЕКСТ З ДОКУМЕНТА ===\n{augmented_context}\n\n"
        f"=== ЗАПИТАННЯ КОРИСТУВАЧА ===\n{user_query}"
    )

    # 4.5. Виклик Qwen при temperature = 0.0
    kwargs = dict(
        model=LLM_MODEL,
        temperature=0.0,
        max_tokens=1000,  # безкоштовний тариф Groq: ліміт 1000 вихідних токенів на хвилину
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    if LLM_MODEL.startswith("qwen/qwen3"):
        kwargs["reasoning_effort"] = "none"  # без цього Qwen3 друкує міркування в тегах <think>
    response = client.chat.completions.create(**kwargs)
    answer = response.choices[0].message.content or ""
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    return answer, unique_docs


# 5. Експеримент зі стратегіями фрагментації (табл. 7.2)
CONFIGS = [
    ("A (Дрібні без перекриття)", 300, 0),
    ("B (Збалансовані - еталон)", 800, 150),
    ("C (Надмірне перекриття)", 800, 400),
    ("D (Монолітні блоки)", 2000, 200),
]


def run_chunking_experiment(raw_docs, query: str = IN_DOMAIN_QUERY):
    import pandas as pd

    embedding_model = get_embedding_model()
    rows = []
    for name, size, overlap in CONFIGS:
        chunks = split_documents(raw_docs, size, overlap)
        rr = redundancy_ratio(chunks, raw_docs)

        # Тимчасова колекція в оперативній пам'яті (без persist_directory)
        t0 = time.perf_counter()
        tmp_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name=f"exp_{size}_{overlap}",
            collection_metadata={"hnsw:space": "cosine"},
        )
        t_index = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = tmp_db.similarity_search_with_score(query, k=10)
        t_search = (time.perf_counter() - t0) * 1000
        sims = [1.0 - d for _, d in res]
        texts = [" ".join(doc.page_content.split()) for doc, _ in res]
        top_doc = res[0][0]
        rows.append({
            "Конфігурація": name,
            "Розмір": size,
            "Перекриття": overlap,
            "Чанків N": len(chunks),
            "RR, %": round(rr, 1),
            "Similarity top-1": round(sims[0], 3),
            "Similarity сер. top-5": round(sum(sims[:5]) / 5, 3),
            "Стор. top-1": top_doc.metadata.get("page", 0) + 1,
            "Унікальних у top-10": len(set(texts)),
            "Індексація, с": round(t_index, 1),
            "Пошук, мс": round(t_search, 1),
        })
        print(f"[+] {name}: N = {len(chunks)}, RR = {rr:.1f} %, similarity = {sims[0]:.3f}")
        tmp_db.delete_collection()

    return pd.DataFrame(rows)


class _Tee:
    """Дублює вивід консолі у файл (результати для звіту)."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


if __name__ == "__main__":
    import pandas as pd

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs("results", exist_ok=True)
    sys.stdout = _Tee("results/console_log.txt")

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF
    raw_docs = load_and_preprocess_pdf(pdf_path)
    clean_len = sum(len(d.page_content) for d in raw_docs)
    print(f"[+] Документ: {pdf_path} | сторінок з текстом: {len(raw_docs)} | "
          f"довжина очищеного тексту: {clean_len} символів")
    print(f"[+] Цільовий запит (In-Domain): {IN_DOMAIN_QUERY}\n")

    # Крок 2 (пп. 1-6): порівняння конфігурацій A-D
    df = run_chunking_experiment(raw_docs)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)
    print("\n=== Таблиця 7.2. Дослідження стратегій фрагментації тексту ===")
    print(df.to_string(index=False))
    df.to_csv("results/chunking_experiment.csv", index=False, encoding="utf-8-sig")

    # Робоче сховище: конфігурація B (800 / 150), постійна директорія
    print("\n=== Створення робочого векторного сховища (конфігурація B: 800 / 150) ===")
    chunks_b = split_documents(raw_docs, 800, 150)
    vector_db = init_vector_store(chunks_b, force_reload=True)

    unique_docs, n_raw = retrieve_unique(vector_db, IN_DOMAIN_QUERY, top_k=5)
    print(f"\n[*] Пошук: отримано {n_raw} кандидатів (k = 10), після дедуплікації залишено {len(unique_docs)}:")
    for i, (doc, dist) in enumerate(unique_docs, 1):
        print(f"   #{i} | Стор. {doc.metadata.get('page', 0) + 1} | Схожість: {1 - dist:.3f} | "
              f"{doc.page_content[:90]}...")
    print("\n[√] Готово. Запуск вебінтерфейсу: streamlit run app.py")
