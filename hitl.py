# Демонстрація всіх 4 завдань ДЗ2:
# 1. Plan-and-Execute
# 2. Persistence(SqliteSaver) + відновлення після перезапуску + незалежність thread_id
# 3. Agentic RAG(ChromaDB) vs аналітичні tools
# 4. Human-in-the-Loop(interrupt -> approve / reject / edit)
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from plan_execute import build_plan_execute_app
DB_PATH = "agent_state.db"

def make_initial_state(query: str, max_steps_per_run: int = 0) -> dict:
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "max_steps_per_run": max_steps_per_run,
    }


def demo_persistence_and_threads() -> None:
    print("\n================ 1. PERSISTENCE & THREADS ================")
    query = (
        "Проведи аудит marble_out: перевір retention на iOS в США, "
        "знайди найпроблемніший рівень у воронці 1-6 та дай рекомендації з бази знань щодо ребалансу."
    )
    cfg_1 = {"configurable": {"thread_id": "session-persist-001"}}

    # Крок А: запуск із зупинкою після 1-го кроку
    app, conn = build_plan_execute_app(DB_PATH)
    res_part = app.invoke(make_initial_state(query, max_steps_per_run=1), config=cfg_1)
    print(f"[Запуск 1] Зупинено на кроці: {res_part['current_step']} / {len(res_part['plan'])}")
    conn.close()  # Імітація падіння/перезапуску процесу

    # Крок Б: "Перезапуск" - нове підключення до agent_state.db і відновлення стану
    app2, conn2 = build_plan_execute_app(DB_PATH)
    saved = app2.get_state(cfg_1)
    print(f"[Відновлено з SQLite] step={saved.values['current_step']}, results={len(saved.values['results'])}")

    # Знімаємо ліміт і продовжуємо з того самого місця (через update_state + invoke(None))
    app2.update_state(cfg_1, {"max_steps_per_run": 0}, as_node="replanner")
    res_final = app2.invoke(None, config=cfg_1)
    print(f"[Завершено після відновлення] completed={res_final['completed']}, всього результатів={len(res_final['results'])}")

    # Крок В: Незалежність іншого thread_id
    cfg_2 = {"configurable": {"thread_id": "session-independent-002"}}
    state_2 = app2.get_state(cfg_2)
    print(f"[Незалежна сесія session-independent-002] state.values порожній: {not bool(state_2.values)}")
    conn2.close()


def demo_agentic_rag() -> None:
    print("\n================ 2. AGENTIC RAG VS TOOLS ================")
    app, conn = build_plan_execute_app(DB_PATH)

    # Запит А: довідковий (має обрати search_knowledge)
    q_rag = "Які бенчмарки D1/D7 retention для казуальних puzzle-ігор у США та правила масштабування UA-бюджету?"
    res_rag = app.invoke(make_initial_state(q_rag), config={"configurable": {"thread_id": "rag-demo-1"}})
    print("[RAG-запит] Результати кроків:")
    for r in res_rag["results"]:
        print("  -", r[:160])

    # Запит Б: розрахунковий (має обрати calculate_unit_economics, БЕЗ RAG)
    q_calc = "Порахуй ROAS D7 та LTV для кампанії з CPI=$2.00 і ARPU D7=$1.10."
    res_calc = app.invoke(make_initial_state(q_calc), config={"configurable": {"thread_id": "rag-demo-2"}})
    print("[Calc-запит] Результати кроків:")
    for r in res_calc["results"]:
        print("  -", r[:160])

    conn.close()


def demo_hitl_scenarios() -> None:
    print("\n================ 3. HUMAN-IN-THE-LOOP (HITL) ================")
    app, conn = build_plan_execute_app(DB_PATH)
    risky_query = "Збільш денний бюджет кампанії UA_US_IOS_01 до $1500 через високий ROAS."

    # Сценарій 1: APPROVE
    cfg_approve = {"configurable": {"thread_id": "hitl-approve"}}
    paused = app.invoke(make_initial_state(risky_query), config=cfg_approve)
    print(f"[HITL Approve] Зупинка на interrupt: {paused.get('__interrupt__')}")
    res_app = app.invoke(Command(resume={"decision": "approve"}), config=cfg_approve)
    print(f"[HITL Approve] Підсумок: {res_app['results'][-1]}")

    # Сценарій 2: REJECT
    cfg_reject = {"configurable": {"thread_id": "hitl-reject"}}
    app.invoke(make_initial_state(risky_query), config=cfg_reject)
    res_rej = app.invoke(
        Command(resume={"decision": "reject", "reason": "Перевищує ліміт +30% на 48 годин"}),
        config=cfg_reject,
    )
    print(f"[HITL Reject] Підсумок: {res_rej['results'][-1]}")

    # Сценарій 3: EDIT (Зменшуємо бюджет з $1500 до $800)
    cfg_edit = {"configurable": {"thread_id": "hitl-edit"}}
    app.invoke(make_initial_state(risky_query), config=cfg_edit)
    res_ed = app.invoke(
        Command(resume={
            "decision": "edit",
            "args": {
                "campaign_id": "UA_US_IOS_01",
                "new_daily_budget_usd": 800.0,
                "reason": "Скориговано оператором у межах правила +30%",
            },
        }),
        config=cfg_edit,
    )
    print(f"[HITL Edit] Підсумок: {res_ed['results'][-1]}")
    conn.close()


if __name__ == "__main__":
    demo_persistence_and_threads()
    demo_agentic_rag()
    demo_hitl_scenarios()
    print(f"\nУсі демонстрації завершено. Стан збережено у {DB_PATH}.")

