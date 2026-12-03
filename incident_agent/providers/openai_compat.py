"""Any OpenAI-compatible chat endpoint: Groq (free tier), Ollama (fully local), OpenAI, OpenRouter."""

from __future__ import annotations

import json
import os

import openai

from .base import REQUEST_TIMEOUT_S, Provider, ToolCall, ToolResult, Turn, Usage, shorten

PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
    "openai": (None, "OPENAI_API_KEY"),
}


class OpenAICompatProvider(Provider):
    def __init__(self, model: str, system: str, tools: list[dict], flavour: str = "openai"):
        super().__init__(model, system, tools)
        self.name = flavour
        base_url, key_env = PRESETS.get(flavour, (None, "OPENAI_API_KEY"))
        base_url = os.environ.get("OPENAI_BASE_URL", base_url)
        key = os.environ.get(key_env) if key_env else "ollama"
        if not key:
            raise RuntimeError(f"{key_env} is not set")
        self.client = openai.OpenAI(base_url=base_url, api_key=key, max_retries=0, timeout=REQUEST_TIMEOUT_S)
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self._tools = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def generate(self, use_tools: bool = True) -> Turn:
        kwargs = dict(model=self.model, messages=self.messages, temperature=0.2)
        if use_tools:
            kwargs.update(tools=self._tools, tool_choice="auto")
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))

        entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]
        self.messages.append(entry)
        u = resp.usage
        usage = Usage(input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                      output_tokens=getattr(u, "completion_tokens", 0) or 0)
        return Turn(text=msg.content or "", tool_calls=calls, usage=usage,
                    stop_reason=choice.finish_reason or "", model=resp.model or self.model)

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            self.messages.append({"role": "tool", "tool_call_id": r.call.id, "content": r.content})

    def compact(self, keep_last: int, max_chars: int) -> int:
        # Group tool messages by the assistant turn they answer; keep the last `keep_last` groups intact.
        groups, cur = [], []
        for m in self.messages:
            if m["role"] == "tool":
                cur.append(m)
            elif cur:
                groups.append(cur); cur = []
        if cur:
            groups.append(cur)
        removed = 0
        for g in groups[:-keep_last] if keep_last else groups:
            for m in g:
                m["content"], n = shorten(m["content"], max_chars)
                removed += n
        return removed
