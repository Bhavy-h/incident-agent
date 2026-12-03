from __future__ import annotations

import os
import uuid

from google import genai
from google.genai import types

from .base import REQUEST_TIMEOUT_S, Provider, ToolCall, ToolResult, Turn, Usage, shorten


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, model: str, system: str, tools: list[dict]):
        super().__init__(model, system, tools)
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (get a free key at https://aistudio.google.com)")
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000))
        self.contents: list[types.Content] = []
        self._tools = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["parameters"])
            for t in tools
        ])]

    def add_user(self, text: str) -> None:
        self.contents.append(types.Content(role="user", parts=[types.Part(text=text)]))

    def generate(self, use_tools: bool = True) -> Turn:
        config = types.GenerateContentConfig(
            system_instruction=self.system,
            tools=self._tools if use_tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self.client.models.generate_content(model=self.model, contents=self.contents, config=config)

        cand = resp.candidates[0] if resp.candidates else None
        content = cand.content if cand and cand.content else None
        text_parts, calls = [], []
        for part in (content.parts or []) if content else []:
            if part.function_call:
                fc = part.function_call
                calls.append(ToolCall(id=fc.id or f"call_{uuid.uuid4().hex[:8]}", name=fc.name, args=dict(fc.args or {})))
            elif part.text and not part.thought:
                text_parts.append(part.text)
        if content is not None:
            # Append the native content so thought signatures are sent back intact.
            self.contents.append(content)

        um = resp.usage_metadata
        usage = Usage(
            input_tokens=(um.prompt_token_count or 0) if um else 0,
            output_tokens=(um.candidates_token_count or 0) if um else 0,
            cached_input_tokens=(um.cached_content_token_count or 0) if um else 0,
            thinking_tokens=(um.thoughts_token_count or 0) if um else 0,
        )
        stop = str(cand.finish_reason) if cand and cand.finish_reason else (
            f"blocked:{resp.prompt_feedback.block_reason}" if resp.prompt_feedback else "no_candidate")
        return Turn(text="".join(text_parts), tool_calls=calls, usage=usage, stop_reason=stop, model=self.model)

    def add_tool_results(self, results: list[ToolResult]) -> None:
        parts = [types.Part(function_response=types.FunctionResponse(
            id=r.call.id, name=r.call.name,
            response={"error": r.content} if r.is_error else {"output": r.content}))
            for r in results]
        self.contents.append(types.Content(role="user", parts=parts))

    def compact(self, keep_last: int, max_chars: int) -> int:
        # Only function_response parts (our tool outputs) are shortened. Model turns, which carry
        # thought signatures, are never touched.
        turns = [c for c in self.contents if c.parts and any(p.function_response for p in c.parts)]
        removed = 0
        for content in turns[:-keep_last] if keep_last else turns:
            for i, part in enumerate(content.parts):
                fr = part.function_response
                if not fr or not fr.response:
                    continue
                key = "output" if "output" in fr.response else "error" if "error" in fr.response else None
                if key is None or not isinstance(fr.response[key], str):
                    continue
                new, n = shorten(fr.response[key], max_chars)
                if n:
                    removed += n
                    content.parts[i] = types.Part(function_response=types.FunctionResponse(
                        id=fr.id, name=fr.name, response={key: new}))
        return removed
