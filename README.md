# Plan-and-Execute Агент(LangGraph + SqliteSaver + Agentic RAG + HITL)

## 1. Архітектура
Агент для домену **Game Analytics & LiveOps** побудований на LangGraph `StateGraph` із трьома вузлами:
- **planner** - формує структурований `V_Plan`(`goal`, `steps`) через `with_structured_output`.
- **executor** - послідовно виконує поточний крок плану, викликаючи доменні tools або `search_knowledge`. Перед викликом ризикового інструмента зупиняє граф через `interrupt()`.
- **replanner** - оцінює прогрес і повертає `V_ReplanDecision`(`continue` / `replan` / `finish`).

## 2. База знань(Agentic RAG)
Використано **ChromaDB**(`PersistentClient` у `./chroma_db`) із 10 документами: бенчмарки Retention(Tier-1/Tier-3), правила ребалансу bottleneck-рівнів, політика масштабування UA-бюджетів(+20–30% раз на 48 год), DDA, Soft Launch та рекламні формати. Агент самостійно вирішує, коли викликати `search_knowledge`, а коли - аналітичні tools(`get_cohort_retention`, `calculate_unit_economics`, `analyze_level_funnel`).

## 3. Ризиковий tool та HITL Flow
Ризикова дія - `adjust_ua_budget(campaign_id, new_daily_budget_usd, reason)`, оскільки зміна денного бюджету UA напряму впливає на витрати студії.
Перед виконанням `executor` викликає `interrupt()` і зберігає стан у `agent_state.db`(`SqliteSaver`). Оператор відновлює граф через `Command(resume=...)` за одним із трьох сценаріїв: `approve`, `reject` або `edit`(зміна суми бюджету).

## 4. Інструкція запуску
```bash
pip install -r requirements.txt

# Варіант OpenRouter:
export OPENROUTER_API_KEY="sk-or-v1-..."

# Запуск усіх демонстрацій(генерує agent_state.db та ./chroma_db):
python hitl.py