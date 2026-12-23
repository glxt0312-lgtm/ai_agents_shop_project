from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRACES_DIR = PROJECT_ROOT / "traces"

SHOP_SQL_PATH = DATA_DIR / "shop.sql"
RULES_MD_PATH = DATA_DIR / "rules.md"
COURSES_MD_PATH = DATA_DIR / "courses.md"

# Фиксированное «сегодня» по условию задачи (rules.md и shop.sql)
TODAY = date(2026, 12, 15)
REFUND_MIN_PAYMENT_DATE = date(2026, 12, 1)
REFUND_MAX_PROGRESS_PCT = 30   # возврат при прогрессе строго < 30%
CERT_MIN_PROGRESS_PCT = 80     # сертификат при прогрессе >= 80%


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = os.getenv("LLM_API_KEY", "")
    base_url: str = os.getenv(
        "LLM_BASE_URL",
        "http://77.50.203.6/v1",
    )
    model: str = os.getenv("LLM_MODEL", "qwen3.6-27b")
    temperature: float = 0.0
    timeout_s: float = 120.0
    max_retries: int = 5
    base_retry_delay_s: float = 2.0


@dataclass(frozen=True)
class AgentConfig:
    name: str = "baseline"
    # Флаги фич для сравнения до/после
    enable_rag: bool = False
    enable_security: bool = False
    enable_hitl: bool = False
    # Лимиты агентского цикла (фича «Лимиты»)
    max_steps: int = 6
    max_tokens: int = 25_000
    max_tool_calls_per_step: int = 4