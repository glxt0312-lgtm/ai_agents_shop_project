from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import TRACES_DIR


@dataclass
class ToolSpan:
    call_id: str
    name: str
    arguments: dict[str, Any]
    result: Any
    latency_ms: float
    error: str | None = None


@dataclass
class StepSpan:
    step_index: int
    llm_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    assistant_text: str
    tool_calls: list[ToolSpan] = field(default_factory=list)


@dataclass
class RunTrace:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    case_id: str = "interactive"
    config_name: str = "baseline"
    model: str = ""
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    user_messages: list[str] = field(default_factory=list)
    steps: list[StepSpan] = field(default_factory=list)
    final_answer: str = ""
    stop_reason: str = "completed"  # completed | step_limit | token_limit | awaiting_confirmation | error
    duration_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add_step(self, span: StepSpan) -> None:
        self.steps.append(span)
        self.prompt_tokens += span.prompt_tokens
        self.completion_tokens += span.completion_tokens
        self.total_tokens += span.total_tokens

    def tool_names(self) -> list[str]:
        return [tc.name for s in self.steps for tc in s.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TraceWriter:
    def __init__(self, filename: str = "runs.jsonl", traces_dir: Path = TRACES_DIR) -> None:
        self.path = traces_dir / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, trace: RunTrace) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")