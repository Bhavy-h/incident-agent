"""Provider-neutral interface for a tool-calling chat model.

Each provider keeps its conversation in its own native format, because the
native objects carry things we must send back unchanged (Gemini thought
signatures, Claude thinking blocks). The agent only sees Turn / ToolCall.

Contract: generate() appends the model's turn to history ONLY after a
successful call, so a failed call can simply be retried.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str
    model: str
    extra: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    call: ToolCall
    content: str
    is_error: bool = False


REQUEST_TIMEOUT_S = 90  # a stalled request must not hang a run forever

ELIDED_NOTE = ("…[older tool output shortened to save tokens: {n} characters removed. "
               "Call the tool again if you need the full text.]")


def shorten(text: str, max_chars: int) -> tuple[str, int]:
    """Keep the head of an old tool output; return (new_text, chars_removed)."""
    if len(text) <= max_chars or "older tool output shortened" in text:
        return text, 0
    removed = len(text) - max_chars
    return text[:max_chars] + ELIDED_NOTE.format(n=removed), removed


class Provider(ABC):
    name: str = "base"

    def __init__(self, model: str, system: str, tools: list[dict]):
        self.model = model
        self.system = system
        self.tools = tools

    @abstractmethod
    def add_user(self, text: str) -> None: ...

    @abstractmethod
    def generate(self, use_tools: bool = True) -> Turn: ...

    @abstractmethod
    def add_tool_results(self, results: list[ToolResult]) -> None: ...

    def compact(self, keep_last: int, max_chars: int) -> int:
        """Shrink tool outputs older than the last `keep_last` tool turns. Returns characters removed.
        Default: not supported (0)."""
        return 0

    @staticmethod
    def is_retryable(exc: Exception) -> bool:
        """Rate limits, overload, 5xx and network failures are worth retrying; other 4xx are not.

        A *daily* quota 429 is not retryable: waiting seconds or minutes will not help.
        """
        if _DAILY_QUOTA.search(str(exc)):
            return False
        code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if isinstance(code, int):
            return code == 408 or code == 429 or code >= 500
        # Transport failures (connection dropped mid-request, reset, read timeout). Phase 2 eval:
        # httpx.RemoteProtocolError "Server disconnected without sending a response" was treated as
        # fatal and killed a run, although resending the same request is safe.
        for e in (exc, exc.__cause__, exc.__context__):
            if e is not None and _is_transport_error(e):
                return True
        return False

    @staticmethod
    def retry_after(exc: Exception) -> Optional[float]:
        """Server-suggested wait in seconds, if the error carries one."""
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is not None:
            try:
                v = headers.get("retry-after")
                if v is not None:
                    return float(v)
            except (TypeError, ValueError):
                pass
        m = _RETRY_HINT.search(str(exc))
        return float(m.group(1)) if m else None


_TRANSPORT_NAMES = ("Connection", "Timeout", "ServerError", "Overloaded", "RemoteProtocol",
                    "ProtocolError", "ReadError", "WriteError", "Disconnected")


def _load_http_libs():
    # The SDKs use httpx (older releases) or httpx2 (current releases); support both.
    import importlib
    libs = []
    for name in ("httpx", "httpx2"):
        try:
            libs.append(importlib.import_module(name))
        except ImportError:
            pass
    return tuple(libs)


_HTTP_LIBS = _load_http_libs()


def _is_transport_error(exc: BaseException) -> bool:
    for mod in _HTTP_LIBS:
        if isinstance(exc, mod.TransportError):
            return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return any(s in type(exc).__name__ for s in _TRANSPORT_NAMES)


_RETRY_HINT = re.compile(r"(?:retry in|retryDelay['\"]?\s*:\s*['\"]?)\s*(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_DAILY_QUOTA = re.compile(r"PerDay|per day|requests_per_day", re.IGNORECASE)
