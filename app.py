"""
Лабораторна робота № 8. Вебінтерфейс автономного AI-агента (Streamlit):
чат, трасування ReAct (Thought / Action / Observation), Human-in-the-Loop і FinOps-телеметрія.
Запуск:  streamlit run app.py
"""
import os
import time
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

load_dotenv()

import agent_engine as eng

st.set_page_config(page_title="AI Agent & FinOps Lab 8", page_icon="🤖", layout="wide")
st.title("🤖 Автономний AI-Агент (LangGraph, HITL та FinOps)")
st.caption("Лабораторна робота № 8: Цикли ReAct, відмовостійкість та аудит обчислювальних витрат · "
           "Могіш І. В., ІСТ-41, варіант 10")

env_key = os.getenv("GROQ_API_KEY", "")
MODELS = [m for m in os.getenv("LAB8_MODELS", "llama-3.3-70b-versatile,llama-3.1-8b-instant").split(",") if m]

with st.sidebar:
    st.header("⚙️ Налаштування системи")
    groq_key = st.text_input("Groq API Key:", value=env_key, type="password")
    if env_key:
        st.success("Ключ завантажено з .env")
    # Вибір моделі для порівняльного тестування (Frontier vs SLM)
    selected_model = st.selectbox("Оберіть модель LLM (Model Routing):", MODELS)

    st.markdown("---")
    st.subheader("💲 Тарифи API (FinOps, $ / 1M токенів)")
    default_in, default_out = eng.MODEL_PRICES.get(selected_model, (0.0, 0.0))
    cost_input = st.number_input("Вхідні токени (Prompt):", value=float(default_in), format="%.3f")
    cost_output = st.number_input("Вихідні токени (Output):", value=float(default_out), format="%.3f")

    if st.button("🧹 Очистити сесію / Новий діалог"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.agent_graph = None
        st.session_state.is_paused = False
        st.rerun()

# Ініціалізація стану сесії та унікального thread_id для Checkpointer (MemorySaver)
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if st.session_state.get("agent_graph") is None or st.session_state.get("current_model") != selected_model:
    if groq_key or env_key:
        st.session_state.agent_graph = eng.build_agent_graph(groq_key or env_key, selected_model)
        st.session_state.current_model = selected_model

config = {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 12}

user_query = st.text_input("Введіть завдання для агента:")
if st.button("🚀 Виконати завдання", type="primary"):
    active_key = groq_key or env_key
    if not active_key:
        st.error("Введіть Groq API Key у бічному меню або у файлі .env!")
    elif not user_query.strip():
        st.warning("Введіть текст запиту.")
    else:
        # Новий thread_id — чистий замір токенів кожного сценарію
        st.session_state.thread_id = str(uuid.uuid4())
        config["configurable"]["thread_id"] = st.session_state.thread_id
        eng.TOOL_EVENTS.clear()
        st.session_state.run_model = selected_model
        t0 = time.time()
        with st.spinner("Агент аналізує задачу та викликає інструменти..."):
            try:
                _, is_paused = eng.run_graph_until_interrupt_or_end(
                    st.session_state.agent_graph, {"messages": [HumanMessage(content=user_query)]}, config)
                st.session_state.is_paused = is_paused
                st.session_state.error = None
            except Exception as e:
                st.session_state.is_paused = False
                st.session_state.error = str(e)
        st.session_state.last_latency = round(time.time() - t0, 2)

if st.session_state.get("error"):
    st.error(f"Помилка виконання графа: {st.session_state.error}")

# Відображення поточного стану графа, HITL-підтвердження та FinOps-метрик
graph = st.session_state.get("agent_graph")
if graph:
    snapshot = graph.get_state(config)
    messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []

    if st.session_state.get("is_paused") and snapshot.next:
        tool_call = next(tc for tc in messages[-1].tool_calls if tc["name"] == "register_official_request")
        st.warning("✋ **Контроль людини (HITL):** Агент підготував запис до офіційного реєстру "
                   f"`{eng.REGISTRY_FILE}`. Граф зупинено перед вузлом `tools`.")
        st.json(tool_call["args"])
        col_ok, col_cancel, _ = st.columns([2, 2, 6])
        with col_ok:
            if st.button("✅ Підтвердити запис"):
                t_res = time.time()
                _, paused = eng.run_graph_until_interrupt_or_end(graph, None, config)
                st.session_state.last_latency += round(time.time() - t_res, 2)
                st.session_state.is_paused = paused
                st.rerun()
        with col_cancel:
            if st.button("❌ Відхилити"):
                # Замість виконання інструменту в історію записується відмова оператора
                graph.update_state(config, {"messages": [ToolMessage(
                    content="Оператор ВІДХИЛИВ реєстрацію заявки. Запис у реєстр не виконано.",
                    tool_call_id=tool_call["id"], name=tool_call["name"])]}, as_node="tools")
                _, paused = eng.run_graph_until_interrupt_or_end(graph, None, config)
                st.session_state.is_paused = paused
                st.rerun()

    # Результати та трасування
    if messages and not (st.session_state.get("is_paused") and snapshot.next):
        col_res, col_trace = st.columns([6, 4])
        with col_res:
            st.subheader("🎯 Фінальна відповідь агента:")
            st.markdown(messages[-1].content)

            u = eng.usage_summary(messages, st.session_state.get("run_model", selected_model))
            total_cost = (u["prompt_tokens"] * cost_input + u["completion_tokens"] * cost_output) / 1_000_000
            st.info(
                f"⏱ **Латентність:** {st.session_state.get('last_latency', 0)} с | "
                f"🔁 **Ітерацій LLM:** {u['steps']} | "
                f"🧮 **Реальні токени:** {u['prompt_tokens'] + u['completion_tokens']} "
                f"(In: {u['prompt_tokens']}, Out: {u['completion_tokens']}) | "
                f"💲 **Вартість:** ${total_cost:.6f}"
            )
            st.caption("Токени по ітераціях (In / Out): " +
                       " → ".join(f"{i}/{o}" for i, o in u["per_step"]))
            if eng.TOOL_EVENTS:
                with st.expander("🛠 Журнал інструментів (Retry / Fallback)", expanded=True):
                    st.code("\n".join(eng.TOOL_EVENTS), language=None)

        with col_trace:
            st.subheader("🧠 Трасування кроків (ReAct Trace):")
            step_num = 1
            for m in messages:
                if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                    if m.content:
                        st.markdown(f"💭 **Thought:** {m.content}")
                    for tc in m.tool_calls:
                        with st.expander(f"Крок #{step_num}: Action → `{tc['name']}`", expanded=True):
                            st.write(f"**Аргументи:** `{tc['args']}`")
                        step_num += 1
                elif isinstance(m, ToolMessage):
                    st.caption(f"👁 Observation `{m.name}`: {m.content[:200]}...")
