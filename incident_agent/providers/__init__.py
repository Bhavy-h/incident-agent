from __future__ import annotations

from .base import Provider, ToolCall, ToolResult, Turn, Usage

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",   # gemini-2.5-flash now 404s for new keys
    "anthropic": "claude-opus-5-5",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "qwen2.5:7b-instruct",
    "openai": "gpt-4o-mini",
}


# Free-tier requests/minute, used when LLM_RPM / --rpm is not given. 0 = no client-side pacing.
DEFAULT_RPM = {"gemini": 12, "groq": 25, "anthropic": 0, "ollama": 0, "openai": 0}


def make_provider(name: str, model: str | None, system: str, tools: list[dict]) -> Provider:
    model = model or DEFAULT_MODELS.get(name)
    if name == "gemini":
        from .gemini import GeminiProvider
        return GeminiProvider(model, system, tools)
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(model, system, tools)
    if name in ("groq", "ollama", "openai"):
        from .openai_compat import OpenAICompatProvider
        return OpenAICompatProvider(model, system, tools, flavour=name)
    raise ValueError(f"unknown provider {name!r}; choose from {sorted(DEFAULT_MODELS)}")


__all__ = ["Provider", "ToolCall", "ToolResult", "Turn", "Usage", "make_provider", "DEFAULT_MODELS", "DEFAULT_RPM"]
