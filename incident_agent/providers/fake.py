"""A scripted provider for tests: no network, deterministic."""

from __future__ import annotations

from typing import Callable, Union

from .base import Provider, ToolCall, ToolResult, Turn, Usage

Step = Union[Turn, Callable[["FakeProvider"], Turn], Exception]


class FakeProvider(Provider):
    name = "fake"

    def __init__(self, script: list[Step], model: str = "fake-model", system: str = "", tools: list | None = None):
        super().__init__(model, system, tools or [])
        self.script = list(script)
        self.history: list[tuple[str, object]] = []

    def add_user(self, text: str) -> None:
        self.history.append(("user", text))

    def generate(self, use_tools: bool = True) -> Turn:
        if not self.script:
            raise RuntimeError("FakeProvider script exhausted")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        turn = step(self) if callable(step) else step
        self.history.append(("assistant", turn))
        return turn

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.history.append(("tools", results))


def text(t: str) -> Turn:
    return Turn(text=t, tool_calls=[], usage=Usage(10, 5), stop_reason="stop", model="fake-model")


def calls(*specs: tuple[str, dict]) -> Turn:
    return Turn(text="", tool_calls=[ToolCall(id=f"c{i}", name=n, args=a) for i, (n, a) in enumerate(specs)],
                usage=Usage(100, 20), stop_reason="tool_use", model="fake-model")
