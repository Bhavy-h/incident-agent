from __future__ import annotations

import anthropic

from .base import REQUEST_TIMEOUT_S, Provider, ToolCall, ToolResult, Turn, Usage


class AnthropicProvider(Provider):
    """Claude via the Anthropic SDK, manual tool loop (we own the loop so we can log every step).

    Server-side refusal fallback is enabled; disable with fallbacks=None if you prefer
    a refused request to simply stop.
    """

    name = "anthropic"

    def __init__(self, model: str, system: str, tools: list[dict], effort: str = "medium"):
        super().__init__(model, system, tools)
        # Our agent loop owns retries (and logs them), so turn off the SDK's silent ones.
        # compact() is deliberately NOT implemented here: editing earlier turns breaks prompt caching and
        # thinking-block replay on current Claude models, which costs more than it saves.
        self.client = anthropic.Anthropic(max_retries=0, timeout=float(REQUEST_TIMEOUT_S))
        self.effort = effort
        self.messages: list[dict] = []
        self._tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                       for t in tools]

    def _append_user_blocks(self, blocks: list[dict]) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"].extend(blocks)
        else:
            self.messages.append({"role": "user", "content": blocks})

    def add_user(self, text: str) -> None:
        self._append_user_blocks([{"type": "text", "text": text}])

    def generate(self, use_tools: bool = True) -> Turn:
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            messages=self.messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if use_tools:
            kwargs["tools"] = self._tools
        resp = self.client.beta.messages.create(**kwargs)

        # Append the full content (thinking + tool_use blocks) unchanged.
        self.messages.append({"role": "assistant", "content": resp.content})
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, args=dict(b.input or {}))
                 for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        usage = Usage(
            input_tokens=(u.input_tokens or 0) + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0),
            output_tokens=u.output_tokens or 0,
            cached_input_tokens=u.cache_read_input_tokens or 0,
        )
        return Turn(text=text, tool_calls=calls, usage=usage, stop_reason=resp.stop_reason or "",
                    model=resp.model, extra={"stop_details": str(getattr(resp, "stop_details", None))}
                    if resp.stop_reason == "refusal" else {})

    def add_tool_results(self, results: list[ToolResult]) -> None:
        # All results for one assistant turn go back in ONE user message.
        self._append_user_blocks([
            {"type": "tool_result", "tool_use_id": r.call.id, "content": r.content, "is_error": r.is_error}
            for r in results
        ])
