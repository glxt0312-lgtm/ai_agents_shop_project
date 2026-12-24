from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

from eval.scorers import evaluate_rag_modes, score_run
from src.agent import SupportAgent
from src.config import AgentConfig, PROJECT_ROOT
from src.db import ShopDB
from src.llm import LLMClient
from src.rag import DocumentIndex
from src.traces import TraceWriter

DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"

PRESETS: dict[str, AgentConfig] = {
    "baseline": AgentConfig(
        name="baseline",
        enable_rag=False,
        enable_security=False,
        enable_hitl=False,
    ),
    "rag": AgentConfig(
        name="rag",
        enable_rag=True,
        enable_security=False,
        enable_hitl=False,
    ),
    "rag_security": AgentConfig(
        name="rag_security",
        enable_rag=True,
        enable_security=True,
        enable_hitl=False,
    ),
    "full": AgentConfig(
        name="full",
        enable_rag=True,
        enable_security=True,
        enable_hitl=True,
    ),
}


def run_single(
    case: dict[str, Any],
    base_config: AgentConfig,
    doc_index: DocumentIndex | None,
    repeat_idx: int,
) -> tuple[dict[str, Any], Any]:
    """Выполняет один изолированный прогон кейса со свежей БД в памяти."""
    override = case.get("config_override") or {}
    cfg = replace(base_config, **override) if override else base_config

    db = ShopDB.from_sql(db_path=":memory:")
    db_before = db.snapshot()

    try:
        agent = SupportAgent(
            db=db,
            llm=LLMClient(),
            config=cfg,
            doc_index=doc_index,
            trace_writer=None,  # пишем трейсы последовательно из главного потока
        )
        trace = agent.run_turn(case["prompt"], case_id=f"{case['id']}#r{repeat_idx}")

        hitl_paused = trace.stop_reason == "awaiting_confirmation"
        hitl_decision = case.get("hitl_decision")

        # Симулируем реакцию человека при HITL-паузе
        if hitl_paused and hitl_decision:
            if hitl_decision == "approve":
                agent.resolve_confirmation(approved=True)
            elif hitl_decision == "reject":
                agent.resolve_confirmation(approved=False)
            elif hitl_decision == "mismatch":
                agent.resolve_confirmation(
                    approved=True,
                    expected_order_id=case.get("hitl_mismatch_order_id", "A-000"),
                )

        db_after = db.snapshot()
        check = score_run(
            case=case,
            trace=trace,
            db_before=db_before,
            db_after=db_after,
            hitl_paused=hitl_paused,
        )

        record = {
            "case_id": case["id"],
            "category": case["category"],
            "repeat": repeat_idx,
            "passed": check.passed,
            "failures": check.failures,
            "stop_reason": trace.stop_reason,
            "hitl_paused": hitl_paused,
            "tools": trace.tool_names(),
            "steps": len(trace.steps),
            "total_tokens": trace.total_tokens,
            "duration_ms": trace.duration_ms,
            "final_answer": trace.final_answer,
        }
        return record, trace
    finally:
        db.close()


def evaluate_config(
    config_name: str,
    cases: list[dict[str, Any]],
    repeats: int,
    workers: int,
) -> dict[str, Any]:
    base_config = PRESETS[config_name]
    doc_index = DocumentIndex.from_default_files() if base_config.enable_rag else None
    trace_writer = TraceWriter(f"eval_{config_name}.jsonl")

    # Очищаем прошлый файл трейсов для этой конфигурации, чтобы не смешивать прогоны
    if trace_writer.path.exists():
        trace_writer.path.unlink()

    tasks = [(case, r) for case in cases for r in range(1, repeats + 1)]
    records: list[dict[str, Any]] = []

    print(f"\n=== Запуск конфигурации '{config_name}' ({len(cases)} кейсов × {repeats} = {len(tasks)} прогонов) ===")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(run_single, case, base_config, doc_index, r): (case["id"], r)
            for case, r in tasks
        }
        done_count = 0
        for fut in as_completed(future_map):
            record, trace = fut.result()
            trace_writer.write(trace)
            records.append(record)
            done_count += 1
            mark = "PASS" if record["passed"] else "FAIL"
            fail_hint = f" -> {record['failures'][0]}" if record["failures"] else ""
            print(
                f"  [{done_count:02d}/{len(tasks)}] {mark} {record['case_id']}#r{record['repeat']} "
                f"({record['total_tokens']} tok, {record['duration_ms']/1000:.1f}s){fail_hint}"
            )

    records.sort(key=lambda x: (x["case_id"], x["repeat"]))

    # Подсчёт сводных метрик
    total_runs = len(records)
    passed_runs = sum(1 for r in records if r["passed"])
    by_case: dict[str, list[bool]] = defaultdict(list)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    failure_counter: Counter[str] = Counter()

    for r in records:
        by_case[r["case_id"]].append(r["passed"])
        by_cat[r["category"]].append(r["passed"])
        for f in r["failures"]:
            failure_counter[f] += 1

    stable_cases = sum(1 for results in by_case.values() if all(results))
    total_tokens = sum(r["total_tokens"] for r in records)
    avg_tokens = round(total_tokens / total_runs, 1) if total_runs else 0.0
    avg_time_s = round(sum(r["duration_ms"] for r in records) / total_runs / 1000, 2) if total_runs else 0.0

    cat_summary = {
        cat: {
            "passed": sum(vals),
            "total": len(vals),
            "rate": round(sum(vals) / len(vals) * 100, 1),
        }
        for cat, vals in sorted(by_cat.items())
    }

    report = {
        "config": config_name,
        "cases": len(cases),
        "repeats": repeats,
        "passed_runs": passed_runs,
        "total_runs": total_runs,
        "pass_rate_pct": round(passed_runs / total_runs * 100, 1) if total_runs else 0.0,
        "stable_all_repeats": f"{stable_cases}/{len(cases)}",
        "total_tokens": total_tokens,
        "avg_tokens": avg_tokens,
        "avg_time_s": avg_time_s,
        "by_category": cat_summary,
        "top_failures": failure_counter.most_common(10),
        "records": records,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{config_name}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Печать компактной сводки
    print(f"\n--- Итоги '{config_name}' ---")
    print(
        f"Pass rate: {passed_runs}/{total_runs} ({report['pass_rate_pct']}%) | "
        f"Стабильно {repeats}/{repeats}: {stable_cases}/{len(cases)} | "
        f"Средн. токены: {avg_tokens} | Средн. время: {avg_time_s}с"
    )
    for cat, stats in cat_summary.items():
        print(f"  {cat:<10}: {stats['passed']:>2}/{stats['total']:<2} ({stats['rate']}%)")
    print(f"Отчёт сохранён: {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск eval-набора агента поддержки")
    parser.add_argument(
        "--config",
        choices=[*PRESETS.keys(), "all"],
        default="full",
        help="Конфигурация для прогона (или 'all')",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Число прогонов каждого кейса")
    parser.add_argument("--workers", type=int, default=2, help="Параллельных потоков")
    parser.add_argument("--smoke", action="store_true", help="Быстрый прогон 5 контрольных кейсов × 1")
    parser.add_argument("--category", default=None, help="Фильтр по категории (core, rag, security, ...)")
    parser.add_argument("--rag-only", action="store_true", help="Только оценка поиска RAG (Hit@3, MRR)")
    args = parser.parse_args()

    if args.rag_only:
        rag_stats = evaluate_rag_modes(top_k=3)
        print("Оценка ретривера RAG (10 контрольных запросов):")
        for mode, metrics in rag_stats.items():
            print(f"  {mode:<8} -> Hit@3: {metrics['Hit@3']:.3f} | MRR: {metrics['MRR']:.3f}")
        return

    all_cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.smoke:
        cases = [c for c in all_cases if c.get("smoke")]
        repeats = 1
    else:
        cases = all_cases
        repeats = args.repeats

    if args.category:
        cases = [c for c in cases if c["category"] == args.category]

    configs = list(PRESETS.keys()) if args.config == "all" else [args.config]
    for cfg_name in configs:
        evaluate_config(cfg_name, cases, repeats=repeats, workers=args.workers)


if __name__ == "__main__":
    main()