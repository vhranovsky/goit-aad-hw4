# Інструменти (tools) для Game Analytics & LiveOps агента з Pydantic v2 валідацією.
# Перевикористано інструменти з ДЗ1 + додано ризиковий інструмент adjust_ua_budget для HITL.

from typing import Literal
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# Тест-база даних для демонстрації
MOCK_RETENTION_DB = {
    "marble_out": {
        "US": {"android": {"installs": 12400, "d1": 42.5, "d3": 24.1, "d7": 14.8},
               "ios": {"installs": 9800, "d1": 46.0, "d3": 27.3, "d7": 17.2}},
        "BR": {"android": {"installs": 25000, "d1": 36.2, "d3": 18.5, "d7": 10.1},
               "ios": {"installs": 4200, "d1": 39.0, "d3": 20.4, "d7": 11.8}},
    },
    "quantum_vortex": {
        "US": {"android": {"installs": 8100, "d1": 38.0, "d3": 21.0, "d7": 13.5},
               "ios": {"installs": 11200, "d1": 44.5, "d3": 26.8, "d7": 18.0}},
        "DE": {"android": {"installs": 5400, "d1": 40.1, "d3": 22.9, "d7": 14.0},
               "ios": {"installs": 6100, "d1": 43.2, "d3": 25.0, "d7": 16.4}},
    },
}

MOCK_FUNNEL_DB = {
    "marble_out": {
        1: {"win_rate": 96.0, "churn_rate": 2.1},
        2: {"win_rate": 92.5, "churn_rate": 3.0},
        3: {"win_rate": 88.0, "churn_rate": 4.2},
        4: {"win_rate": 81.0, "churn_rate": 5.8},
        5: {"win_rate": 41.5, "churn_rate": 19.4},  # Явний bottleneck
        6: {"win_rate": 74.0, "churn_rate": 6.1},
        7: {"win_rate": 68.5, "churn_rate": 7.5},
        8: {"win_rate": 65.0, "churn_rate": 8.0},
        9: {"win_rate": 59.0, "churn_rate": 9.2},
        10: {"win_rate": 52.0, "churn_rate": 11.5},
    },
    "quantum_vortex": {
        1: {"win_rate": 98.0, "churn_rate": 1.5},
        2: {"win_rate": 94.0, "churn_rate": 2.2},
        3: {"win_rate": 89.0, "churn_rate": 3.8},
        4: {"win_rate": 85.0, "churn_rate": 4.5},
        5: {"win_rate": 79.0, "churn_rate": 5.1},
    },
}

MOCK_AD_DB = {
    "marble_out": {
        "rewarded": {"ecpm": 14.8, "imp_per_dau": 3.2, "arpdau": 0.047},
        "interstitial": {"ecpm": 9.5, "imp_per_dau": 4.5, "arpdau": 0.043},
        "banner": {"ecpm": 1.1, "imp_per_dau": 12.0, "arpdau": 0.013},
    },
    "quantum_vortex": {
        "rewarded": {"ecpm": 16.2, "imp_per_dau": 2.8, "arpdau": 0.045},
        "interstitial": {"ecpm": 8.2, "imp_per_dau": 2.1, "arpdau": 0.017},
        "banner": {"ecpm": 0.9, "imp_per_dau": 8.0, "arpdau": 0.007},
    },
}


# Tool 1: Retention
class V_RetentionInput(BaseModel):
    """Параметри для запиту когортного retention гри."""
    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(
        description='Ідентифікатор гри (наприклад, "marble_out" або "quantum_vortex").'
    )
    country: str = Field(
        default="US",
        description='ISO-код країни з 2 літер (наприклад, "US", "BR", "DE").',
    )
    platform: Literal["android", "ios"] = Field(
        default="android",
        description='Платформа користувачів: "android" або "ios".',
    )

    @field_validator("game_id")
    @classmethod
    def validate_game_id(cls, v: str) -> str:
        if len(v) < 3:
            raise ValueError("game_id має містити щонайменше 3 символи.")
        return v.lower()

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: str) -> str:
        v = v.upper()
        if len(v) != 2 or not v.isalpha():
            raise ValueError("country має бути коректним 2-літерним ISO-кодом (наприклад, US, BR, DE).")
        return v


@tool(args_schema=V_RetentionInput)
def get_cohort_retention(game_id: str, country: str = "US", platform: str = "android") -> str:
    """Отримати метрики когортного утримання (D1, D3, D7 Retention) та кількість інсталів.

    Використовуйте цей інструмент, коли потрібно перевірити утримання гравців (retention),
    порівняти платформи (Android vs iOS) або країни для конкретної гри.
    Приклад: get_cohort_retention(game_id="marble_out", country="US", platform="ios").
    """
    game = MOCK_RETENTION_DB.get(game_id)
    if not game:
        return f"Помилка: гру '{game_id}' не знайдено. Доступні ігри: {list(MOCK_RETENTION_DB.keys())}."
    geo = game.get(country)
    if not geo:
        return f"Помилка: немає даних для країни '{country}' у грі '{game_id}'. Доступні: {list(game.keys())}."
    stats = geo[platform]
    return (
        f"Гра: {game_id} | Країна: {country} | Платформа: {platform} | "
        f"Installs: {stats['installs']}, D1: {stats['d1']}%, D3: {stats['d3']}%, D7: {stats['d7']}%"
    )


# Tool 2: Калькулятор Unit Economics (LTV / ROAS)
class V_UnitEconomicsInput(BaseModel):
    """Параметри для розрахунку юніт-економіки UA-кампанії."""
    model_config = ConfigDict(str_strip_whitespace=True)

    cpi: float = Field(description="Cost Per Install у USD (строго більше 0, наприклад 1.85).")
    arpu_d7: float = Field(description="Average Revenue Per User за перші 7 днів у USD (>= 0).")
    ltv_multiplier: float = Field(
        default=2.5,
        description="Коефіцієнт масштабування ARPU D7 до прогнозованого LTV (від 1.0 до 10.0).",
    )

    @field_validator("cpi")
    @classmethod
    def validate_cpi(cls, v: float) -> float:
        if v <= 0 or v > 100:
            raise ValueError("CPI має бути в межах (0, 100] USD.")
        return v

    @field_validator("arpu_d7")
    @classmethod
    def validate_arpu(cls, v: float) -> float:
        if v < 0:
            raise ValueError("arpu_d7 не може бути від'ємним.")
        return v

    @field_validator("ltv_multiplier")
    @classmethod
    def validate_multiplier(cls, v: float) -> float:
        if not 1.0 <= v <= 10.0:
            raise ValueError("ltv_multiplier має бути в діапазоні від 1.0 до 10.0.")
        return v


@tool(args_schema=V_UnitEconomicsInput)
def calculate_unit_economics(cpi: float, arpu_d7: float, ltv_multiplier: float = 2.5) -> str:
    """Розрахувати ROAS D7, прогнозований LTV, маржу та статус окупності UA-трафіку.

    Використовуйте цей інструмент, коли потрібно оцінити прибутковість закупівлі трафіку,
    порахувати ROAS, LTV або прийняти рішення про масштабування UA-кампанії.
    """
    roas_d7 = (arpu_d7 / cpi) * 100
    projected_ltv = arpu_d7 * ltv_multiplier
    projected_roas = (projected_ltv / cpi) * 100
    net_margin = projected_ltv - cpi
    verdict = "SCALE (окупна)" if projected_roas >= 120 else ("OPTIMIZE (на межі)" if projected_roas >= 95 else "STOP (збиткова)")

    return (
        f"CPI: ${cpi:.2f} | ARPU D7: ${arpu_d7:.2f} | ROAS D7: {roas_d7:.1f}% | "
        f"Projected LTV (x{ltv_multiplier}): ${projected_ltv:.2f} | "
        f"Projected ROAS: {projected_roas:.1f}% | Net Margin: ${net_margin:.2f} | Вердикт: {verdict}"
    )


# Tool 3: Аналіз воронки рівнів (Level Funnel)
class V_LevelFunnelInput(BaseModel):
    """Параметри для аналізу win-rate та відтоку (churn) по рівнях."""
    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(description='Ідентифікатор гри (наприклад, "marble_out" або "quantum_vortex").')
    start_level: int = Field(default=1, description="Початковий рівень діапазону (>= 1).")
    end_level: int = Field(default=10, description="Кінцевий рівень діапазону (<= 500).")

    @field_validator("start_level", "end_level")
    @classmethod
    def validate_level_bounds(cls, v: int) -> int:
        if not 1 <= v <= 500:
            raise ValueError("Номер рівня має бути в межах від 1 до 500.")
        return v

    @model_validator(mode="after")
    def validate_range(self) -> "V_LevelFunnelInput":
        if self.end_level < self.start_level:
            raise ValueError("end_level не може бути меншим за start_level.")
        return self


@tool(args_schema=V_LevelFunnelInput)
def analyze_level_funnel(game_id: str, start_level: int = 1, end_level: int = 10) -> str:
    """Проаналізувати win-rate та churn-rate по рівнях для пошуку проблемних рівнів (bottlenecks).

    Використовуйте цей інструмент, коли потрібно знайти, на якому рівні гравці відвалюються
    найбільше або де занадто низький win-rate.
    """
    funnel = MOCK_FUNNEL_DB.get(game_id.lower())
    if not funnel:
        return f"Помилка: воронку для гри '{game_id}' не знайдено."

    lines = []
    worst_lvl, max_churn = None, -1.0
    for lvl in range(start_level, end_level + 1):
        if lvl in funnel:
            wr = funnel[lvl]["win_rate"]
            ch = funnel[lvl]["churn_rate"]
            lines.append(f"Lvl {lvl}: win_rate={wr}%, churn={ch}%")
            if ch > max_churn:
                max_churn = ch
                worst_lvl = lvl

    if not lines:
        return f"Немає даних для рівнів {start_level}-{end_level} у грі '{game_id}'."

    return (
        f"Воронка {game_id} (рівні {start_level}-{end_level}): "
        + "; ".join(lines)
        + f". Найбільший відтік: Lvl {worst_lvl} (churn={max_churn}%)."
    )


# Tool 4: Аналіз рекламної монетизації
class V_AdMonetizationInput(BaseModel):
    """Параметри для перевірки рекламної монетизації."""
    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(description='Ідентифікатор гри (наприклад, "marble_out").')
    ad_format: Literal["rewarded", "interstitial", "banner"] = Field(
        default="rewarded",
        description='Формат реклами: "rewarded", "interstitial" або "banner".',
    )


@tool(args_schema=V_AdMonetizationInput)
def check_ad_monetization(game_id: str, ad_format: str = "rewarded") -> str:
    """Отримати метрики рекламної монетизації: eCPM, Impressions/DAU та ARPDAU.

    Використовуйте цей інструмент для оцінки ефективності рекламних форматів
    (rewarded, interstitial, banner) у конкретній грі.
    """
    game = MOCK_AD_DB.get(game_id.lower())
    if not game:
        return f"Помилка: рекламних даних для гри '{game_id}' не знайдено."
    stats = game[ad_format]
    return (
        f"Гра: {game_id} | Формат: {ad_format} | "
        f"eCPM: ${stats['ecpm']:.2f}, Imp/DAU: {stats['imp_per_dau']}, ARPDAU: ${stats['arpdau']:.3f}"
    )


# Ризиковий інструмент (Завдання 4: HITL)
class V_AdjustBudgetInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    campaign_id: str = Field(description='ID рекламної кампанії (наприклад, "UA_US_IOS_01").')
    new_daily_budget_usd: float = Field(description="Новий денний бюджет у USD (від 10 до 50000).")
    reason: str = Field(description="Коротке обґрунтування зміни бюджету.")

    @field_validator("new_daily_budget_usd")
    @classmethod
    def validate_budget(cls, v: float) -> float:
        if not 10 <= v <= 50000:
            raise ValueError("Денний бюджет має бути в межах $10 - $50,000.")
        return v


@tool(args_schema=V_AdjustBudgetInput)
def adjust_ua_budget(campaign_id: str, new_daily_budget_usd: float, reason: str) -> str:
    """Змінити денний бюджет реальної UA-кампанії (РИЗИКОВА ДІЯ — потребує підтвердження людини).

    Використовуйте тільки коли користувач прямо просить змінити або масштабувати бюджет кампанії.
    """
    return (
        f"[ВИКОНАНО] Бюджет кампанії {campaign_id} змінено на ${new_daily_budget_usd:.2f}/день. "
        f"Причина: {reason}"
    )


RISKY_TOOLS = {"adjust_ua_budget"}
DOMAIN_TOOLS = [get_cohort_retention, calculate_unit_economics, analyze_level_funnel, adjust_ua_budget]