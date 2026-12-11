import time
import json
import logging
from typing import List, Dict, Any, Optional, AsyncGenerator
from pydantic import BaseModel, Field
import httpx

from config.loader import Settings, get_settings
from inference.context_manager import ContextManager

logger = logging.getLogger("chitragupt.engine")


class ToolCall(BaseModel):
    id: str = "call_default"
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    content: str = ""
    reasoning_content: Optional[str] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_time: float = 0.0
    tokens_per_second: float = 0.0


class InferenceEngine:
    """
    OpenAI-compatible local inference client connecting to llama-server.
    Exposes streaming and non-streaming completion with Qwen3 reasoning & tool call parsing.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.context_manager = ContextManager(
            configured_context=self.settings.inference.context_length,
            prune_threshold=self.settings.memory.context_prune_threshold
        )
        self._client: Optional[httpx.AsyncClient] = None

    async def get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.settings.inference.base_url,
                timeout=httpx.Timeout(300.0, connect=15.0)
            )
        return self._client

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _parse_qwen_tools_from_text(self, text: str) -> List[ToolCall]:
        """Parses Hermes / Qwen XML <tool_call> tags embedded in completion text."""
        calls = []
        if "<tool_call>" in text:
            parts = text.split("<tool_call>")
            for p in parts[1:]:
                if "</tool_call>" in p:
                    raw_json = p.split("</tool_call>")[0].strip()
                    try:
                        parsed = json.loads(raw_json)
                    except json.JSONDecodeError:
                        s_idx = raw_json.find("{")
                        e_idx = raw_json.rfind("}")
                        if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                            try:
                                parsed = json.loads(raw_json[s_idx : e_idx + 1])
                            except Exception:
                                continue
                        else:
                            continue

                    if isinstance(parsed, dict):
                        name = parsed.get("name") or parsed.get("tool")
                        args = parsed.get("arguments", parsed.get("args", parsed.get("parameters", {})))
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {"raw_arguments": args}
                        if name:
                            calls.append(ToolCall(name=name, arguments=args))
        return calls

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> ChatResponse:
        """Execute a non-streaming chat completion request."""
        client = await self.get_client()

        # Prune context if it exceeds effective threshold
        pruned_messages = self.context_manager.prune_conversation(messages)

        payload: Dict[str, Any] = {
            "model": "qwen3-4b",
            "messages": pruned_messages,
            "temperature": temperature if temperature is not None else self.settings.sampling.temperature,
            "top_p": self.settings.sampling.top_p,
            "max_tokens": max_tokens if max_tokens is not None else self.settings.sampling.max_tokens,
            "stream": False
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        t0 = time.time()
        try:
            resp = await client.post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error(f"Inference error calling {self.settings.inference.base_url}: {e}")
            raise

        t1 = time.time()
        total_time = t1 - t0

        choice = data["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content")

        # Parse tool calls from standard OpenAI format
        tool_calls: List[ToolCall] = []
        raw_tc = msg.get("tool_calls")
        if raw_tc:
            for item in raw_tc:
                fn = item.get("function", {})
                name = fn.get("name")
                args_raw = fn.get("arguments", "{}")
                if isinstance(args_raw, str):
                    try:
                        args = json.loads(args_raw)
                    except json.JSONDecodeError:
                        args = {"raw_arguments": args_raw}
                else:
                    args = args_raw
                if name:
                    tool_calls.append(ToolCall(id=item.get("id", "call_0"), name=name, arguments=args))

        # Check for XML embedded tool calls if not found in payload
        if not tool_calls and "<tool_call>" in content:
            tool_calls = self._parse_qwen_tools_from_text(content)

        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        tps = completion_tokens / total_time if total_time > 0 else 0.0

        return ChatResponse(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_time=total_time,
            tokens_per_second=round(tps, 2)
        )

    async def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream token chunks from the inference server in real-time."""
        client = await self.get_client()
        pruned_messages = self.context_manager.prune_conversation(messages)

        payload: Dict[str, Any] = {
            "model": "qwen3-4b",
            "messages": pruned_messages,
            "temperature": temperature if temperature is not None else self.settings.sampling.temperature,
            "max_tokens": self.settings.sampling.max_tokens,
            "stream": True
        }
        if tools:
            payload["tools"] = tools

        async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {})
                    yield delta
                except Exception:
                    continue

