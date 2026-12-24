from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path("eval/results")
CONFIGS = ("baseline", "rag", "rag_security", "full")
CATS = ("core", "rag", "security", "limits", "hitl", "edge")


def main() -> None:
    print("| Конфигурация | Pass rate | Стабильно 3/3 | core | rag | security | limits | hitl | edge | Ср. токены | Всего токенов | Ср. время |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name in CONFIGS:
        path = RESULTS_DIR / f"{name}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        cats = d["by_category"]
        cat_cells = " | ".join(
            f"{cats[c]['rate']}%" if c in cats else "-" for c in CATS
        )
        print(
            f"| `{name}` | {d['passed_runs']}/{d['total_runs']} ({d['pass_rate_pct']}%) | "
            f"{d['stable_all_repeats']} | {cat_cells} | "
            f"{d['avg_tokens']:.0f} | {d['total_tokens']} | {d['avg_time_s']:.2f}с |"
        )


if __name__ == "__main__":
    main()