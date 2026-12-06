"""
Лабораторна робота № 8. Автономний AI-агент (ReAct, Function Calling, HITL, FinOps).
Варіант 10: ліквідація академічної заборгованості
(база знань — ChromaDB з ЛР7: «Положення про організацію освітнього процесу» КНУ ім. В. Стефаника).

Інструменти агента:
  search_academic_regulations — семантичний пошук у ./chroma_db_storage (RAG-вузол ЛР7);
  get_live_currency_rate      — курс НБУ з Retry (2 спроби, експоненційна пауза) і Fallback-кешем;
  safe_calculator             — детермінований калькулятор (regex + AST, без __builtins__);
  register_official_request   — запис заявки в requests_registry.json (лише після схвалення людиною).
"""
import ast
import json
import operator
import os
import re
import time
import warnings
from functools import lru_cache

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import requests
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db_storage"
REGISTRY_FILE = "./requests_registry.json"

# Локальний резервний кеш курсів на випадок збою API НБУ (Fallback)
FALLBACK_RATES = {"USD": 41.50, "EUR": 45.10, "PLN": 10.35}

# Тарифи Groq, $ за 1 млн токенів (input, output) — для FinOps-аудиту
MODEL_PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}

REFUSAL_OUT_OF_SCOPE = "Запит виходить за межі компетенції асистента університету."

# Журнал службових подій інструментів (Retry/Fallback) — показується в консолі та в UI
TOOL_EVENTS = []


def _log(event: str):
    line = f"{time.strftime('%H:%M:%S')} {event}"
    TOOL_EVENTS.append(line)
    print(line, flush=True)


@lru_cache(maxsize=1)
def _vector_db():
    """Векторна база ЛР7 відкривається один раз (модель ембеддінгів ~470 МБ)."""
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(persist_directory=CHROMA_PERSIST_DIR, embedding_function=embedding_model)


@tool
def search_academic_regulations(query: str) -> str:
    """Виконує семантичний пошук у нормативних документах університету (ChromaDB).
    Використовуй для будь-яких питань про правила, норми, терміни, перескладання,
    академічну заборгованість, відрахування. Аргумент query — повне речення українською, близьке
    до формулювання нормативного тексту (наприклад: «повторне складання екзаменів допускається не більше
    ... разів: викладачеві, комісії»). Повертає до 5 фрагментів (схожість >= 0.50) з номерами сторінок [Стор. N]."""
    if not os.path.exists(CHROMA_PERSIST_DIR):
        return "Помилка: сховище ChromaDB не знайдено."
    docs = _vector_db().similarity_search_with_score(query, k=5)
    results = [
        f"[Стор. {d.metadata.get('page', 0) + 1} | схожість {1.0 - dist:.2f}]: {d.page_content.strip()}"
        for d, dist in docs
        if (1.0 - dist) >= 0.50
    ]
    return "\n---\n".join(results) if results else "Релевантних положень не знайдено."


@tool
def get_live_currency_rate(currency_code: str, simulate_failure: bool = False) -> str:
    """Повертає актуальний офіційний курс валюти до гривні від НБУ (bank.gov.ua).
    currency_code — трилітерний код ISO 4217 (USD, EUR, PLN ...).
    Параметр simulate_failure: якщо True — імітує збій мережі для тестування
    відмовостійкості (Retry + Fallback)."""
    clean_code = currency_code.strip().upper()
    url = f"https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={clean_code}&json"

    max_attempts, t0 = 2, 1.0
    for attempt in range(1, max_attempts + 1):
        try:
            if simulate_failure:
                raise requests.exceptions.HTTPError("503 Service Unavailable (simulate_failure=True)")
            resp = requests.get(url, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                return f"Валюту '{clean_code}' не знайдено в довіднику НБУ."
            item = data[0]
            _log(f"[NBU] спроба {attempt}: OK, 1 {clean_code} = {item['rate']} UAH на {item['exchangedate']}")
            return (f"Офіційний курс НБУ на {item['exchangedate']}: 1 {clean_code} = {item['rate']} UAH "
                    f"(джерело: bank.gov.ua)")
        except Exception as exc:
            _log(f"[RETRY] спроба {attempt}/{max_attempts} невдала: {exc}")
            if attempt < max_attempts:
                delay = t0 * 2 ** (attempt - 1)  # експоненційне відтермінування t_k = t0 * 2^k
                _log(f"[RETRY] очікування {delay:.0f} с перед повтором")
                time.sleep(delay)

    # Fallback: плавна деградація до локального кешу
    if clean_code in FALLBACK_RATES:
        _log(f"[FALLBACK] API НБУ недоступне — використано резервний кеш: 1 {clean_code} = "
             f"{FALLBACK_RATES[clean_code]} UAH")
        return (f"[FALLBACK CACHE] API НБУ недоступне після {max_attempts} спроб. Резервний курс: "
                f"1 {clean_code} = {FALLBACK_RATES[clean_code]} UAH (неофіційне значення з локального кешу).")
    _log(f"[FALLBACK] курсу {clean_code} немає в кеші")
    return f"Помилка: API НБУ недоступне, а курсу {clean_code} немає в резервному кеші."


_ALLOWED_EXPR = re.compile(r"^[\d\s+\-*/().%]+$")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("завеликий степінь")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"недозволений елемент виразу: {type(node).__name__}")


@tool
def safe_calculator(expression: str) -> str:
    """Виконує точні математичні розрахунки (+, -, *, /, //, %, **, дужки).
    expression — лише числа й оператори, наприклад '15 + 10 + 2 * 2 - 1' або '(36000 / 60) / 10.35'.
    Змінні, функції, дати й текст не підтримуються."""
    expr = expression.strip().replace(",", ".").replace("×", "*").replace("÷", "/")
    if not expr or len(expr) > 200 or not _ALLOWED_EXPR.match(expr):
        return f"Помилка: недозволені символи у виразі '{expression}'. Дозволено цифри, + - * / % ( ) **."
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)           # власний обхід AST — eval() і __builtins__ не використовуються
    except ZeroDivisionError:
        return "Помилка: ділення на нуль."
    except Exception as exc:
        return f"Помилка обчислення: {exc}"
    if isinstance(value, float):
        value = round(value, 6)
        if value.is_integer():
            value = int(value)
    return f"{expression.strip()} = {value}"


@tool
def register_official_request(applicant: str, topic: str, summary: str) -> str:
    """Реєструє офіційну заявку або фінансовий розрахунок у локальному реєстрі університету (JSON).
    Викликається ЛИШЕ тоді, коли користувач прямо просить зафіксувати/зареєструвати звернення.
    Перед виконанням потребує підтвердження людиною (Human-in-the-Loop)."""
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "applicant": applicant,
        "topic": topic,
        "summary": summary,
    }
    data = []
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    data.append(record)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return f"Заявку успішно зареєстровано у файлі {REGISTRY_FILE} (Запис #{len(data)})."


TOOLS = [search_academic_regulations, get_live_currency_rate, safe_calculator, register_official_request]
SAFE_TOOLS = {"search_academic_regulations", "get_live_currency_rate", "safe_calculator"}

SYSTEM_PROMPT = (
    "Ти — автономний інтелектуальний асистент Карпатського національного університету імені Василя Стефаника.\n"
    "1. Для правил і норм використовуй 'search_academic_regulations' і в відповіді обов'язково вказуй "
    "сторінку джерела у форматі (Стор. N).\n"
    "2. Для курсів валют використовуй 'get_live_currency_rate' і вказуй джерело курсу (НБУ або [FALLBACK CACHE]).\n"
    "3. Усі обчислення виконуй виключно через 'safe_calculator' (лише числа й оператори), "
    "не рахуй подумки.\n"
    "4. Якщо користувач просить зареєструвати заявку чи звіт — викликай 'register_official_request'; "
    "без прямого прохання цей інструмент не викликай.\n"
    "5. Перед кожним викликом інструменту коротко (одним реченням) поясни, навіщо потрібен цей крок.\n"
    "6. Не повторюй однаковий виклик інструменту з тими самими аргументами; роби не більше 5 викликів "
    "інструментів на одне завдання. Якщо два різні пошуки не дали потрібної норми — більше не шукай, "
    "а чесно вкажи у відповіді, що норму не знайдено, і продовжуй інші кроки завдання.\n"
    "7. Якщо запит не стосується університету, його нормативних документів, курсів валют для навчальних "
    f"розрахунків або обчислень — НЕ викликай інструменти і поверни: '{REFUSAL_OUT_OF_SCOPE}'\n"
    "8. Якщо в знайдених фрагментах немає відповіді — так і скажи, не вигадуй норм.\n"
    "Відповідай українською мовою."
)


# ==================== ІНІЦІАЛІЗАЦІЯ ГРАФА LANGGRAPH ====================
def build_agent_graph(groq_api_key: str, model_name: str = "llama-3.3-70b-versatile"):
    extra = {}
    if model_name.startswith("openai/gpt-oss"):
        # gpt-oss — reasoning-моделі: внутрішні міркування теж є вихідними токенами; без обмеження
        # gpt-oss-20b витрачав увесь ліміт на міркування і повертав порожню відповідь
        extra["reasoning_effort"] = "low"
    llm = ChatGroq(model=model_name, api_key=groq_api_key, temperature=0.0, max_tokens=2048, **extra)
    memory = MemorySaver()
    # Граф ReAct: вузол 'agent' (LLM) <-> вузол 'tools'; перед 'tools' — точка переривання (HITL)
    graph = create_react_agent(
        llm,
        tools=TOOLS,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
        interrupt_before=["tools"],
    )
    return graph


# Ліміт ітерацій ReAct (Max_Iterations <= 5). recursion_limit = 12 діє лише в межах ОДНОГО виклику
# graph.stream(); після кожного переривання interrupt_before=["tools"] граф відновлюється новим викликом,
# і лічильник кроків починається спочатку. Тому кількість викликів інструментів контролюється окремо.
MAX_TOOL_CALLS = 5
LIMIT_MESSAGE = ("Ліміт викликів інструментів (Max_Iterations = 5) вичерпано. Інструмент НЕ виконано. "
                 "Сформуй фінальну відповідь лише з уже отриманих даних і чесно вкажи, чого знайти не вдалося.")


def count_tool_calls(messages):
    from langchain_core.messages import AIMessage
    return sum(len(m.tool_calls or []) for m in messages if isinstance(m, AIMessage))


def enforce_iteration_limit(graph, cfg) -> bool:
    """Якщо наступні виклики перевищать ліміт — замість виконання інструментів у стан графа
    записуються відмови (ToolMessage), і LLM отримує останній шанс дати відповідь без інструментів."""
    from langchain_core.messages import ToolMessage
    snapshot = graph.get_state(cfg)
    msgs = snapshot.values.get("messages", [])
    if count_tool_calls(msgs) <= MAX_TOOL_CALLS:
        return False
    pending = msgs[-1].tool_calls or []
    graph.update_state(cfg, {"messages": [ToolMessage(content=LIMIT_MESSAGE, tool_call_id=tc["id"], name=tc["name"])
                                          for tc in pending]}, as_node="tools")
    return True


def run_graph_until_interrupt_or_end(graph, input_data, cfg, on_event=None):
    """Виконує граф, автоматично пропускаючи безпечні інструменти,
    але зупиняючись перед критичним записом у реєстр (HITL). Повертає (snapshot, paused)."""
    def _stream(inp):
        # Retry для кроку LLM: Groq повертає 400 tool_use_failed, коли модель згенерувала невалідний
        # JSON аргументів, або 429 при вичерпанні ліміту TPM. Повтор відновлює граф з останнього
        # checkpoint (graph.stream(None)) з експоненційною паузою t_k = 2 * 2^k с.
        for attempt in range(3):
            try:
                for ev in graph.stream(inp, cfg, stream_mode="values"):
                    if on_event:
                        on_event(ev)
                return
            except Exception as exc:
                msg = str(exc)
                if attempt < 2 and ("tool_use_failed" in msg or "429" in msg or "rate_limit" in msg):
                    delay = 2 * 2 ** attempt
                    _log(f"[LLM-RETRY] спроба {attempt + 1}: {type(exc).__name__}: {msg[:90]}; повтор через {delay} с")
                    time.sleep(delay)
                    inp = None
                    continue
                raise

    _stream(input_data)
    limit_hits = 0
    while True:
        snapshot = graph.get_state(cfg)
        if not snapshot.next:
            return snapshot, False                      # граф дійшов до END
        if enforce_iteration_limit(graph, cfg):         # захисний контур від зациклення
            limit_hits += 1
            _log(f"[LIMIT] перевищено {MAX_TOOL_CALLS} викликів інструментів — виклик скасовано")
            if limit_hits > 1:
                return graph.get_state(cfg), False      # модель ігнорує ліміт — жорстка зупинка
            _stream(None)
            continue
        last_msg = snapshot.values["messages"][-1]
        calls = getattr(last_msg, "tool_calls", None) or []
        if any(tc["name"] == "register_official_request" for tc in calls):
            return snapshot, True                       # зупинка для підтвердження людиною
        _stream(None)                                   # безпечні інструменти — автоматично


def usage_summary(messages, model_name: str):
    """Сума usage_metadata з усіх AIMessage (кожна — одна ітерація LLM) та вартість за тарифом."""
    from langchain_core.messages import AIMessage
    p_tok = c_tok = steps = 0
    per_step = []
    for m in messages:
        if isinstance(m, AIMessage):
            steps += 1
            u = getattr(m, "usage_metadata", None) or {}
            p_tok += u.get("input_tokens", 0)
            c_tok += u.get("output_tokens", 0)
            per_step.append((u.get("input_tokens", 0), u.get("output_tokens", 0)))
    price_in, price_out = MODEL_PRICES.get(model_name, (0.0, 0.0))
    cost = (p_tok * price_in + c_tok * price_out) / 1_000_000
    return {"steps": steps, "prompt_tokens": p_tok, "completion_tokens": c_tok, "cost_usd": cost,
            "per_step": per_step}
