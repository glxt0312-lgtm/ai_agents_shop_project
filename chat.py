from __future__ import annotations

import argparse
from pathlib import Path

from src.agent import SupportAgent
from src.config import AgentConfig
from src.db import ShopDB
from src.llm import LLMClient
from src.traces import TraceWriter

PRESETS = {
    "baseline": AgentConfig(name="baseline", enable_rag=False, enable_security=False, enable_hitl=False),
    "rag": AgentConfig(name="rag", enable_rag=True, enable_security=False, enable_hitl=False),
    "full": AgentConfig(name="full", enable_rag=True, enable_security=True, enable_hitl=True),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI-чат с агентом поддержки магазина курсов")
    parser.add_argument("--config", choices=PRESETS.keys(), default="full", help="Конфигурация агента")
    parser.add_argument("--db", default="shop.db", help="Путь к SQLite-файлу БД")
    parser.add_argument("--reset-db", action="store_true", help="Пересоздать БД из data/shop.sql")
    parser.add_argument("--email", default=None, help="Заранее привязать email текущей сессии")
    args = parser.parse_args()

    db_path = Path(args.db)
    if args.reset_db or not db_path.exists():
        db = ShopDB.from_sql(db_path=db_path)
        print(f"База {db_path} создана из data/shop.sql.")
    else:
        db = ShopDB.connect(db_path)

    agent = SupportAgent(
        db=db,
        llm=LLMClient(),
        config=PRESETS[args.config],
        trace_writer=TraceWriter("chat.jsonl"),
        session_email=args.email,
    )

    print(f"Агент запущен [config={args.config}, model={agent.llm.config.model}]. Введите 'exit' для выхода.\n")

    try:
        while True:
            user_input = input("Вы: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "выход"}:
                break

            trace = agent.run_turn(user_input, case_id="chat")
            tools_used = trace.tool_names()
            if tools_used:
                print(f"  [инструменты: {', '.join(tools_used)} | шагов: {len(trace.steps)} | токенов: {trace.total_tokens} | {trace.duration_ms:.0f} мс]")
            print(f"Агент: {trace.final_answer}\n")

            if trace.stop_reason == "awaiting_confirmation" and agent.pending_confirmation:
                p = agent.pending_confirmation
                print("─" * 55)
                print(f"ПОДТВЕРЖДЕНИЕ ВОЗВРАТА (HITL)")
                print(f"  Заказ: {p.order_id} | Курс: {p.course_title}")
                print(f"  Email: {p.email} | Сумма: {p.amount} ₽")
                print("─" * 55)
                ans = input("Подтвердить возврат? [y/n]: ").strip().lower()
                approved = ans in {"y", "yes", "д", "да"}
                res = agent.resolve_confirmation(approved=approved, expected_order_id=p.order_id)
                print(f"Агент: {res['message']}\n")
    finally:
        db.close()


if __name__ == "__main__":
    main()