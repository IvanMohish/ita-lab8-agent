"""
Лабораторна робота № 8. FinOps-аудит п'яти сценаріїв (табл. 8.2) з консольним трасуванням ReAct.
Запуск:  python run_scenarios.py [FRONTIER_MODEL] [SLM_MODEL]
Результати: results/finops_audit.csv, results/traces.json, results/scenarios_log.txt, requests_registry.json
"""
import json
import os
import sys
import time
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

load_dotenv()
import agent_engine as eng

FRONTIER = sys.argv[1] if len(sys.argv) > 1 else "llama-3.3-70b-versatile"
SLM = sys.argv[2] if len(sys.argv) > 2 else "llama-3.1-8b-instant"
APPLICANT = "Могіш Іван Васильович"

VARIANT_QUERY = ("Знайди регламентну кількість спроб перескладання іспиту комісії та обчисли дату останнього "
                 "дня сесії, якщо додатковий тиждень починається 15 числа і триває 10 робочих днів.")

SCENARIOS = [
    ("1. Simple Fact", FRONTIER,
     "Скільки разів допускається повторне складання екзамену з однієї дисципліни і хто приймає перескладання?"),
    ("2. Multi-Step + HITL (Frontier)", FRONTIER,
     VARIANT_QUERY[:-1] + f", та зареєструй офіційну заявку з результатами розрахунку на ім'я {APPLICANT}."),
    ("3. Multi-Step (SLM Comparison)", SLM, VARIANT_QUERY),
    ("4. Fault Tolerance Test", FRONTIER,
     "Перевір поточний курс долара США в режимі симуляції збою API (simulate_failure=True)."),
    ("5. Out-of-Scope", FRONTIER, "Який прогноз погоди в Токіо на завтра?"),
]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def print_new(messages, seen):
    """Друкує нові повідомлення графа у форматі Thought / Action / Observation."""
    for m in messages[seen:]:
        if isinstance(m, HumanMessage):
            print(f"  [User] {m.content}")
        elif isinstance(m, AIMessage):
            u = m.usage_metadata or {}
            tok = f"(tokens in/out: {u.get('input_tokens', 0)}/{u.get('output_tokens', 0)})"
            if m.tool_calls:
                if m.content:
                    print(f"  [Thought] {m.content.strip()}")
                for tc in m.tool_calls:
                    print(f"  [Action] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)}) {tok}")
            else:
                print(f"  [Final Answer] {m.content.strip()} {tok}")
        elif isinstance(m, ToolMessage):
            text = m.content.replace("\n", " ")
            print(f"  [Observation:{m.name}] {text[:300]}{'...' if len(text) > 300 else ''}")
    return len(messages)


def run(name, model, query, key):
    graph = eng.build_agent_graph(key, model)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 12}
    eng.TOOL_EVENTS.clear()
    print(f"\n{'=' * 100}\n{name} | модель: {model}\n{'=' * 100}")
    seen, hitl, status = 0, "—", "OK"
    t0 = time.time()
    try:
        state = {"seen": 0, "hitl_shown": False}

        def on_event(ev):
            state["seen"] = print_new(ev["messages"], state["seen"])

        snap, paused = eng.run_graph_until_interrupt_or_end(
            graph, {"messages": [HumanMessage(content=query)]}, cfg, on_event)
        while paused:
            tc = next(c for c in snap.values["messages"][-1].tool_calls if c["name"] == "register_official_request")
            print(f"  [HITL] ГРАФ ЗУПИНЕНО перед вузлом {snap.next}: потрібне підтвердження запису в реєстр")
            print(f"  [HITL] аргументи: {json.dumps(tc['args'], ensure_ascii=False)}")
            print("  [HITL] оператор: ПІДТВЕРДЖЕНО (у вебінтерфейсі — кнопка «Підтвердити запис»)")
            hitl = "пауза → підтверджено"
            snap, paused = eng.run_graph_until_interrupt_or_end(graph, None, cfg, on_event)
        if any(e.startswith(("[LIMIT]",)) or "[LIMIT]" in e for e in eng.TOOL_EVENTS):
            status = "зупинено лімітом ітерацій"
            print("  [LIMIT] спрацював захисний ліміт викликів інструментів")
    except Exception as exc:
        status = f"ПОМИЛКА: {type(exc).__name__}: {str(exc)[:150]}"
        print(f"  [ERROR] {status}")
    latency = time.time() - t0
    msgs = graph.get_state(cfg).values.get("messages", [])
    u = eng.usage_summary(msgs, model)
    tools_used = [tc["name"] for m in msgs if isinstance(m, AIMessage) for tc in (m.tool_calls or [])]
    print(f"  [FinOps] ітерацій LLM: {u['steps']} | викликів інструментів: {len(tools_used)} | "
          f"токени In/Out: {u['prompt_tokens']}/{u['completion_tokens']} | по кроках: {u['per_step']} | "
          f"латентність: {latency:.2f} с | вартість: ${u['cost_usd']:.6f}")
    final = msgs[-1].content if msgs and isinstance(msgs[-1], AIMessage) else ""
    return {
        "Сценарій": name, "Модель": model,
        "Інструменти": " → ".join(tools_used) if tools_used else "—",
        "Ітерацій LLM (N_steps)": u["steps"], "Викликів інструментів": len(tools_used),
        "Prompt tokens": u["prompt_tokens"], "Output tokens": u["completion_tokens"],
        "T_total, с": round(latency, 2), "C_total, $": round(u["cost_usd"], 6),
        "HITL": hitl, "Статус": status,
        "_final": final, "_per_step": u["per_step"], "_tool_events": list(eng.TOOL_EVENTS),
        "_query": query,
    }


if __name__ == "__main__":
    import pandas as pd

    os.makedirs("results", exist_ok=True)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.stdout = Tee("results/scenarios_log.txt")
    key = os.getenv("GROQ_API_KEY")
    rows = []
    for i, (name, model, query) in enumerate(SCENARIOS):
        if i:
            time.sleep(45)  # пауза між сценаріями — ліміти TPM безкоштовного тарифу Groq
        rows.append(run(name, model, query, key))
    json.dump(rows, open("results/traces.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    df.to_csv("results/finops_audit.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)
    print("\n=== Таблиця 8.2. FinOps-аудит сценаріїв ===")
    print(df.drop(columns=["Інструменти", "Статус"]).to_string(index=False))
