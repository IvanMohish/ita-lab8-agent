# ЛР8. Автономний AI-агент (LangGraph, Function Calling, HITL, FinOps)

**Дисципліна:** Інтелектуальні технології автоматизації
**Виконав:** Могіш Іван Васильович, ІСТ-41 (варіант 10)
**Перевірила:** Штаєр Лідія Омелянівна

Агент ReAct на `create_react_agent` (LangGraph) з `MemorySaver` і `interrupt_before=["tools"]`, LLM — Groq
(`openai/gpt-oss-120b` як Frontier і `openai/gpt-oss-20b` як SLM; llama-3.3-70b / llama-3.1-8b на ключі недоступні).
База знань — ChromaDB з [ЛР7](https://github.com/IvanMohish/ita-lab7-rag).

| Інструмент | Що робить |
|---|---|
| `search_academic_regulations` | пошук у ChromaDB (k = 5, схожість ≥ 0.50, сторінки) |
| `get_live_currency_rate` | курс НБУ, Retry (2 спроби) + Fallback-кеш, `simulate_failure` |
| `safe_calculator` | regex + AST, без `eval` |
| `register_official_request` | запис у `requests_registry.json` лише після підтвердження людиною |

Додатково: ліміт 5 викликів інструментів (recursion_limit скидається після кожного переривання),
повтор кроку LLM при `tool_use_failed`/429.

## Файли
`agent_engine.py`, `app.py` (Streamlit), `run_scenarios.py` (FinOps-аудит 5 сценаріїв),
`Lab8_Agent_Mohish.ipynb` (Colab), `results/` (журнали, таблиця, реєстр, дефекти першого прогону), `report/` (звіт).

## FinOps-аудит (табл. 8.2)

| Сценарій | Модель | N_steps | In / Out | T, с | $ |
|---|---|---|---|---|---|
| 1. Simple Fact | gpt-oss-120b | 2 | 3200 / 248 | 15.94 | 0.000629 |
| 2. Multi-Step + HITL | gpt-oss-120b | 6 | 18567 / 1145 | 59.83 | 0.003472 |
| 3. Multi-Step SLM | gpt-oss-20b | 1 | 1065 / 306 | 0.65 | 0.000172 |
| 4. Fault Tolerance | gpt-oss-120b | 2 | 2147 / 114 | 1.57 | 0.000390 |
| 5. Out-of-Scope | gpt-oss-120b | 1 | 1021 / 32 | 0.21 | 0.000172 |

Ключ — у `.env` (див. `.env.example`), файл внесено до `.gitignore`.
