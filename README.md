# Агент поддержки магазина онлайн-курсов

Итоговый проект курса «Разработка ИИ-агентов».  
Агент отвечает на вопросы покупателей по правилам магазина (`data/rules.md`) и каталогу курсов (`data/courses.md`), проверяет заказы в SQLite (`data/shop.sql`), выдаёт сертификаты и оформляет возвраты с подтверждением человеком (HITL).

## Структура проекта

```text
shop_agent/
├── data/
│   ├── shop.sql           # БД магазина (фиксированная дата «сегодня»: 2026-12-15)
│   ├── rules.md           # Правила возвратов, сертификатов и доступа
│   └── courses.md         # Описания курсов, преподаватели, требования, расписание
├── src/
│   ├── config.py          # Константы бизнес-логики, настройки LLM и флаги конфигураций
│   ├── db.py              # Работа с SQLite, сброс БД из shop.sql, снимки состояния
│   ├── llm.py             # Универсальный OpenAI-совместимый клиент с backoff-ретраями
│   ├── rag.py             # Чанкинг Markdown по ## и поиск (BM25 + триграммы)
│   ├── tools.py           # 6 инструментов, проверки прав/правил в коде и HITL-состояние
│   ├── traces.py          # Запись JSONL-трейсов (шаги, tool calls, токены, время)
│   └── agent.py           # Собственный агентский цикл (harness) с лимитами
├── eval/
│   ├── dataset.json       # 25 кейсов (core, rag, security, limits, hitl, edge)
│   ├── scorers.py         # Кодовые проверки ответа, траектории, БД + Hit@3/MRR для RAG
│   ├── run_eval.py        # Раннер (3 прогона на кейс, изолированная :memory: БД)
│   ├── inspect_errors.py  # Разбор провалившихся прогонов и промахов ретривера
│   ├── summary_table.py   # Генерация сводной таблицы по результатам конфигураций
│   └── results/           # Сохранённые JSON-отчёты по прогонам
├── traces/                # JSONL-трейсы прогонов eval
├── chat.py                # Интерактивный CLI-чат с агентом и HITL-подтверждением
├── requirements.txt
├── .env.example
└── REPORT.md              # Отчёт по экспериментам, фичам и анализу ошибок
```

## Установка и настройка

Требуется Python 3.10+.

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Создайте `.env` на основе `.env.example` и укажите параметры OpenAI-совместимого API (проект проверялся на `qwen3.6-27b`, переключение на другую модель выполняется только через `.env`):

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=[http://77.50.203.6/v1](http://77.50.203.6/v1)
LLM_MODEL=qwen3.6-27b
```

## Запуск интерактивного чата

```bash
# Полная конфигурация (RAG + Безопасность + HITL) со сбросом БД из data/shop.sql
python chat.py --config full --reset-db

# Другие доступные пресеты: baseline, rag, full
python chat.py --config baseline --reset-db
```

В режиме `full` перед оформлением возврата чат ставит операцию на паузу, выводит карточку с номером заказа, курсом, email и суммой возврата и ждёт явного подтверждения `[y/n]`.

## Запуск eval

```bash
# 1. Автономная оценка качества ретривера RAG (Hit@3 и MRR на 10 запросах, без вызовов LLM)
python -m eval.run_eval --rag-only

# 2. Быстрый smoke-тест (5 контрольных кейсов × 1 прогон)
python -m eval.run_eval --config full --smoke --workers 2

# 3. Полный прогон одной конфигурации (25 кейсов × 3 повтора = 75 прогонов)
python -m eval.run_eval --config full --repeats 3 --workers 2

# 4. Прогон всех четырёх конфигураций подряд (baseline, rag, rag_security, full)
python -m eval.run_eval --config all --repeats 3 --workers 2

# 5. Сводная таблица и разбор ошибок по сохранённым результатам
python -m eval.summary_table
python -m eval.inspect_errors
```

Перед каждым прогоном БД пересоздаётся заново в памяти (`:memory:`), результаты сохраняются в `eval/results/<config>.json`, а подробные трейсы каждого прогона — в `traces/eval_<config>.jsonl`.