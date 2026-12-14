# Завдання 1, 2, 4: LangGraph Plan-and-Execute агент з SqliteSaver та HITL (interrupt).
import operator
import os
import sqlite3
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from knowledge import search_knowledge
from tools import DOMAIN_TOOLS, RISKY_TOOLS


# Початковий план виконання задачі.
class V_Plan(BaseModel):
    goal: str = Field(description="Головна ціль користувача.")
    steps: list[str] = Field(description="Список із 2-5 конкретних послідовних кроків.")


# Рішення replanner після виконання чергового кроку.
class V_ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=виконати наступний крок, replan=оновити залишкові кроки, finish=завершити задачу."
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Новий список залишкових кроків (заповнюється ТІЛЬКИ якщо action='replan').",
    )
    reasoning: str = Field(description="Коротке обґрунтування рішення українською мовою.")


# State графа
class V_PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool
    max_steps_per_run: int  # Дозволяємо штучно зупинити виконання для демонстарції persistence


ALL_TOOLS = [*DOMAIN_TOOLS, search_knowledge]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


# Створюємо LLM.
def build_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Не задано OPENROUTER_API_KEY у змінних середовища.")
    model_name = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash")
    return ChatOpenAI(model=model_name, api_key=api_key, base_url="https://openrouter.ai/api/v1", temperature=0.1)


# Збираємо та компілюємо граф Plan-and-Execute з SqliteSaver.
def build_plan_execute_app(db_path: str = "agent_state.db"):
    llm = build_llm()
    planner_llm = llm.with_structured_output(V_Plan)
    replanner_llm = llm.with_structured_output(V_ReplanDecision)
    executor_llm = llm.bind_tools(ALL_TOOLS)

    # Вузол 1: Planner
    def planner_node(state: V_PlanExecuteState) -> dict:
        user_query = state["messages"][0].content if state["messages"] else ""
        tool_names = ", ".join(TOOLS_BY_NAME.keys())
        prompt = (
            f"Склади чіткий план для задачі: {user_query}\n"
            f"Доступні інструменти: {tool_names}.\n"
            f"Розбий задачу на 2-4 конкретні кроки. Для довідкових правил/бенчмарків плануй search_knowledge, "
            f"для метрик/розрахунків — відповідні аналітичні tools."
        )
        plan: V_Plan = planner_llm.invoke(prompt)
        return {
            "goal": plan.goal,
            "plan": plan.steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "messages": [AIMessage(content=f"[Planner] Ціль: {plan.goal} | Кроки: {plan.steps}")],
        }

    # Вузол 2: Executor (з підтримкою HITL interrupt)
    def executor_node(state: V_PlanExecuteState) -> dict:
        step_idx = state["current_step"]
        plan = state["plan"]

        if step_idx >= len(plan):
            return {"completed": True}

        current_step = plan[step_idx]
        prompt = (
            f"Виконай ОДИН поточний крок плану: {current_step}\n"
            f"Загальна ціль: {state.get('goal', '')}\n"
            f"Результати попередніх кроків: {state.get('results', [])}\n"
            f"Виклич потрібний інструмент, якщо для кроку потрібні дані або дія."
        )
        response = executor_llm.invoke(prompt)
        step_outputs = []

        if getattr(response, "tool_calls", None):
            for tc in response.tool_calls:
                t_name = tc["name"]
                t_args = tc.get("args", {})

                # HITL: зупинка перед ризиковим інструментом
                if t_name in RISKY_TOOLS:
                    decision = interrupt({
                        "action": t_name,
                        "args": t_args,
                        "message": f"Підтвердіть ризикову дію '{t_name}' з параметрами: {t_args}",
                    })

                    # Очікуємо dict: {"decision": "approve" | "reject" | "edit", "args": {...}, "reason": "..."}
                    dec_type = decision.get("decision", "reject") if isinstance(decision, dict) else "reject"

                    if dec_type == "approve":
                        out = TOOLS_BY_NAME[t_name].invoke(t_args)
                        step_outputs.append(f"{t_name} (APPROVED): {out}")
                    elif dec_type == "edit":
                        edited_args = decision.get("args", t_args)
                        out = TOOLS_BY_NAME[t_name].invoke(edited_args)
                        step_outputs.append(f"{t_name} (EDITED {edited_args}): {out}")
                    else:
                        reason = decision.get("reason", "Відхилено оператором") if isinstance(decision, dict) else "Відхилено"
                        step_outputs.append(f"{t_name} (REJECTED): Дію не виконано. Причина: {reason}")
                else:
                    tool_fn = TOOLS_BY_NAME.get(t_name)
                    out = tool_fn.invoke(t_args) if tool_fn else f"Невідомий tool: {t_name}"
                    step_outputs.append(f"{t_name}: {out}")
        else:
            step_outputs.append(str(response.content))

        combined = " | ".join(step_outputs)
        return {
            "current_step": step_idx + 1,
            "results": [*state["results"], f"Крок {step_idx + 1} ({current_step}): {combined}"],
            "messages": [AIMessage(content=f"[Executor] Крок {step_idx + 1}: {combined}")],
        }

    # Вузол 3: Replanner
    def replanner_node(state: V_PlanExecuteState) -> dict:
        step_idx = state["current_step"]
        plan = state["plan"]

        if step_idx >= len(plan):
            return {
                "completed": True,
                "messages": [AIMessage(content="[Replanner] Усі кроки плану виконано. Завершую роботу.")],
            }

        remaining = plan[step_idx:]
        prompt = (
            f"Оціни прогрес виконання задачі.\n"
            f"Ціль: {state.get('goal')}\n"
            f"Виконано {step_idx}/{len(plan)} кроків.\n"
            f"Результати: {state['results']}\n"
            f"Залишились кроки: {remaining}\n"
            f"Обери дію: continue (продовжити), replan (змінити залишкові кроки) або finish (якщо ціль вже повністю досягнута)."
        )

        decision: V_ReplanDecision = replanner_llm.invoke(prompt)
        if decision.action == "finish":
            return {
                "completed": True,
                "messages": [AIMessage(content=f"[Replanner -> FINISH] {decision.reasoning}")]
            }

        if decision.action == "replan" and decision.updated_steps:
            new_plan = [*plan[:step_idx], *decision.updated_steps]
            return {
                "plan": new_plan,
                "messages": [AIMessage(content=f"[Replanner -> REPLAN] {decision.reasoning} | Нові кроки: {decision.updated_steps}")],
            }
        
        return {"messages": [AIMessage(content=f"[Replanner -> CONTINUE] {decision.reasoning}")]}

    # Router для визначення наступного вузла графа
    def should_continue(state: V_PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("completed"):
            return "__end__"

        # Штучна зупинка для демонстрації persistence(якщо задано max_steps_per_run > 0)
        limit = state.get("max_steps_per_run", 0)
        if limit > 0 and state["current_step"] >= limit:
            return "__end__"
        return "executor"

    graph = StateGraph(V_PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_continue)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    app = graph.compile(checkpointer=saver)
    return app, conn

