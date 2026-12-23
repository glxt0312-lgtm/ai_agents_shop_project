from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from src.config import LLMConfig


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    raw_message: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        if not self.config.api_key:
            raise ValueError("LLM_API_KEY не задан. Проверьте файл .env")
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout_s,
            max_retries=0,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000
                return self._parse_response(resp, latency_ms)
            except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
                last_err = exc
                delay = self.config.base_retry_delay_s * (2**attempt)
                print(f"[LLM retry {attempt + 1}/{self.config.max_retries}] {type(exc).__name__}: жду {delay:.0f}с...")
                time.sleep(delay)

        raise RuntimeError(f"LLM запрос не удался после {self.config.max_retries} попыток: {last_err}")

    @staticmethod
    def _parse_response(resp: Any, latency_ms: float) -> LLMResponse:
        msg = resp.choices[0].message
        parsed_calls: list[ToolCallRequest] = []
        raw_tool_calls: list[dict[str, Any]] = []

        for tc in msg.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except json.JSONDecodeError:
                args = {"_parse_error": raw_args}

            parsed_calls.append(
                ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                    raw_arguments=raw_args,
                )
            )
            raw_tool_calls.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": raw_args},
                }
            )

        raw_message: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if raw_tool_calls:
            raw_message["tool_calls"] = raw_tool_calls

        usage = resp.usage
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)

        return LLMResponse(
            content=msg.content or "",
            tool_calls=parsed_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 1),
            raw_message=raw_message,
        )