import re
import logging
from typing import Optional, Callable, Dict, Any, Tuple

logger = logging.getLogger("chitragupt.thinking")

# Pre-compiled regex and tag prefix tuples for C-speed matching
# Supports Qwen/DeepSeek (<think>), Claude (<thinking>), and Hermes (<thought>) reasoning tags
THINK_REGEX = re.compile(r"<(?:think|thinking|thought)>([\s\S]*?)(?:</(?:think|thinking|thought)>|$)", re.IGNORECASE)

OPEN_TAGS = ("<think>", "<thinking>", "<thought>")
CLOSE_TAGS = ("</think>", "</thinking>", "</thought>")

OPEN_THINK_PREFIXES = tuple(sorted({
    tag[:i] for tag in OPEN_TAGS for i in range(1, len(tag))
}, key=len, reverse=True))

CLOSE_THINK_PREFIXES = tuple(sorted({
    tag[:i] for tag in CLOSE_TAGS for i in range(1, len(tag))
}, key=len, reverse=True))


class ThinkingStreamFilter:
    """
    Filters out chain-of-thought (<think>...</think> and reasoning_content) during live streaming
    so that internal agent deliberations are kept strictly in the backend, and only final
    user-facing answer tokens are emitted to the screen.
    """

    def __init__(
        self,
        token_callback: Optional[Callable[[str], None]] = None,
        status_callback: Optional[Callable[[str, Any], None]] = None,
        show_thinking: bool = False
    ):
        self.token_callback = token_callback
        self.status_callback = status_callback
        self.show_thinking = show_thinking

        self.in_think: bool = False
        self.thinking_text: str = ""
        self.content_text: str = ""
        self._buffer: str = ""
        self._has_notified_think_start: bool = False
        self._has_notified_think_end: bool = False

    @staticmethod
    def extract_thinking(text: str) -> Tuple[str, str]:
        """
        Splits text into (clean_content, reasoning).
        Handles <think>...</think> tags embedded in raw model output.
        """
        if not text:
            return "", ""

        matches = THINK_REGEX.findall(text)
        reasoning = "\n".join(m.strip() for m in matches if m.strip())

        # Remove the <think>...</think> tags and content
        clean_content = THINK_REGEX.sub("", text).strip()
        return clean_content, reasoning

    def process_chunk(self, chunk: Dict[str, Any]) -> None:
        """Processes a streaming delta from the inference engine."""
        # 1. Handle native API reasoning_content (e.g. llama.cpp / DeepSeek / Ollama)
        reasoning_delta = chunk.get("reasoning_content") or ""
        if reasoning_delta:
            self.thinking_text += reasoning_delta
            if not self._has_notified_think_start:
                self._has_notified_think_start = True
                if self.status_callback:
                    self.status_callback("thinking_started", {})
            if self.show_thinking and self.token_callback:
                self.token_callback(reasoning_delta)
            return

        # 2. Handle XML <think>...</think> tags embedded in content
        content_delta = chunk.get("content") or ""
        if not content_delta:
            return

        if self._has_notified_think_start and not self._has_notified_think_end and not self.in_think:
            # We received reasoning_content previously, and now we receive normal content
            self._has_notified_think_end = True
            if self.status_callback:
                self.status_callback("thinking_finished", {"length": len(self.thinking_text)})

        self._buffer += content_delta

        while self._buffer:
            if not self.in_think:
                # Look for opening <think>, <thinking>, or <thought>
                earliest_pos = -1
                matched_open_tag = ""
                for tag in OPEN_TAGS:
                    pos = self._buffer.find(tag)
                    if pos != -1 and (earliest_pos == -1 or pos < earliest_pos):
                        earliest_pos = pos
                        matched_open_tag = tag

                if earliest_pos != -1:
                    # Content before opening tag is safe to emit
                    safe_content = self._buffer[:earliest_pos]
                    if safe_content:
                        if self.content_text or safe_content.strip():
                            self.content_text += safe_content
                            if self.token_callback:
                                self.token_callback(safe_content)

                    self.in_think = True
                    self._buffer = self._buffer[earliest_pos + len(matched_open_tag):]

                    if not self._has_notified_think_start:
                        self._has_notified_think_start = True
                        if self.status_callback:
                            self.status_callback("thinking_started", {})
                    continue
                else:
                    # Fast check if buffer ends with a partial prefix of an open think tag
                    if self._buffer.endswith(OPEN_THINK_PREFIXES):
                        for p in OPEN_THINK_PREFIXES:
                            if self._buffer.endswith(p):
                                safe_len = len(self._buffer) - len(p)
                                if safe_len > 0:
                                    safe_chunk = self._buffer[:safe_len]
                                    self.content_text += safe_chunk
                                    if self.token_callback:
                                        self.token_callback(safe_chunk)
                                    self._buffer = self._buffer[safe_len:]
                                break
                        break
                    else:
                        # Entire buffer is regular content
                        self.content_text += self._buffer
                        if self.token_callback:
                            self.token_callback(self._buffer)
                        self._buffer = ""
                        break
            else:
                # We are inside thinking block, looking for closing </think>, </thinking>, or </thought>
                earliest_close_pos = -1
                matched_close_tag = ""
                for tag in CLOSE_TAGS:
                    pos = self._buffer.find(tag)
                    if pos != -1 and (earliest_close_pos == -1 or pos < earliest_close_pos):
                        earliest_close_pos = pos
                        matched_close_tag = tag

                if earliest_close_pos != -1:
                    # Everything before close tag is reasoning
                    think_chunk = self._buffer[:earliest_close_pos]
                    self.thinking_text += think_chunk
                    if self.show_thinking and self.token_callback:
                        self.token_callback(think_chunk)

                    self.in_think = False
                    # Strip any trailing newlines immediately following close tag
                    rest = self._buffer[earliest_close_pos + len(matched_close_tag):]
                    self._buffer = rest.lstrip("\r\n")

                    if not self._has_notified_think_end:
                        self._has_notified_think_end = True
                        if self.status_callback:
                            self.status_callback("thinking_finished", {"length": len(self.thinking_text)})
                    continue
                else:
                    # Fast check for partial prefix of close think tags
                    if self._buffer.endswith(CLOSE_THINK_PREFIXES):
                        for p in CLOSE_THINK_PREFIXES:
                            if self._buffer.endswith(p):
                                safe_len = len(self._buffer) - len(p)
                                if safe_len > 0:
                                    think_chunk = self._buffer[:safe_len]
                                    self.thinking_text += think_chunk
                                    if self.show_thinking and self.token_callback:
                                        self.token_callback(think_chunk)
                                    self._buffer = self._buffer[safe_len:]
                                break
                        break
                    else:
                        # Entire buffer is reasoning text
                        self.thinking_text += self._buffer
                        if self.show_thinking and self.token_callback:
                            self.token_callback(self._buffer)
                        self._buffer = ""
                        break

    def finish(self) -> Tuple[str, str]:
        """
        Flushes any remaining buffer at end of stream.
        Returns (clean_content, reasoning_text).
        """
        if self._buffer:
            if self.in_think:
                self.thinking_text += self._buffer
                if self.show_thinking and self.token_callback:
                    self.token_callback(self._buffer)
            else:
                self.content_text += self._buffer
                if self.token_callback:
                    self.token_callback(self._buffer)
            self._buffer = ""

        if self._has_notified_think_start and not self._has_notified_think_end:
            self._has_notified_think_end = True
            if self.status_callback:
                self.status_callback("thinking_finished", {"length": len(self.thinking_text)})

        clean = self.content_text.strip()
        thinking = self.thinking_text.strip()
        if not clean and thinking:
            clean = thinking
        return clean, thinking
