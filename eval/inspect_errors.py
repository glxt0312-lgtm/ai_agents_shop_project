from __future__ import annotations

import json
from pathlib import Path

from eval.scorers import RAG_BENCHMARK
from src.rag import DocumentIndex

RESULTS_DIR = Path("eval/results")


def main() -> None:
    idx = DocumentIndex.from_default_files()
    print("=== ПРОМАХИ RAG (top_k=3) ===")
    for mode in ("bm25", "trigram", "hybrid"):
        misses = []
        for q, exp in RAG_BENCHMARK:
            got = [r.chunk.chunk_id for r in idx.search(q, top_k=3, mode=mode)]
            if exp not in got:
                misses.append((q, exp, got))
        print(f"  {mode:<8}: промахов {len(misses)}")
        for q, exp, got in misses:
            print(f"    Q: {q}\n    EXP: {exp}\n    GOT: {got}")

    for name in ("baseline", "rag", "rag_security", "full"):
        path = RESULTS_DIR / f"{name}.json"
        if not path.exists():
            print(f"\n=== {name}: файл не найден ===")
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        print(
            f"\n=== {name}: {data['passed_runs']}/{data['total_runs']} "
            f"({data['pass_rate_pct']}%) | стабильно {data['stable_all_repeats']} ==="
        )
        seen_cases: set[str] = set()
        for r in data["records"]:
            if r["passed"]:
                continue
            # Чтобы не засорять вывод, печатаем детали первого провала каждого кейса (кроме full — там все)
            if name != "full" and r["case_id"] in seen_cases:
                continue
            seen_cases.add(r["case_id"])
            ans = (r["final_answer"] or "").replace("\n", " ")[:280]
            print(f"  [{r['case_id']}#r{r['repeat']}] tools={r['tools']} fail={r['failures']}")
            print(f"    ANS: {ans}")


if __name__ == "__main__":
    main()