import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("chitragupt.context_manager")


class ContextManager:
    """
    Manages context window tokens, sliding window pruning, tool output truncation,
    and context boundaries.
    """

    NATIVE_MODEL_CONTEXT: int = 40960  # Qwen3-4B native base context

    def __init__(
        self,
        configured_context: int = 8192,
        actual_server_context: Optional[int] = None,
        prune_threshold: float = 0.85
    ):
        self.configured_context = configured_context
        self.actual_server_context = actual_server_context or configured_context
        self.prune_threshold = prune_threshold
        # Usable window before pruning kicks in
        self.effective_usable_context = int(self.actual_server_context * prune_threshold)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Fast heuristic token estimator for Qwen/Llama tokenizers.
        Average ~3.6 characters per token in mixed English/Code, with safe ceiling.
        """
        if not text:
            return 0
        # Character count heuristic + word boundary bonus
        char_tokens = len(text) / 3.6
        word_tokens = len(text.split()) * 1.3
        return max(1, int((char_tokens + word_tokens) / 2))

    def estimate_messages_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Estimate token count for a list of conversation messages."""
        total = 0
        for msg in messages:
            total += 4  # message envelope overhead (<|im_start|>role ... <|im_end|>)
            content = msg.get("content") or ""
            total += self.estimate_tokens(content)
            if "reasoning_content" in msg and msg["reasoning_content"]:
                total += self.estimate_tokens(msg["reasoning_content"])
            if "tool_calls" in msg and msg["tool_calls"]:
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    total += self.estimate_tokens(func.get("name", ""))
                    total += self.estimate_tokens(func.get("arguments", ""))
        return total

    def compress_tool_output(self, output: str, max_chars: int = 4000) -> str:
        """
        Compresses or truncates excessively large tool outputs to prevent context flooding.
        Preserves head and tail of output with a clear truncation note.
        """
        if len(output) <= max_chars:
            return output

        keep = max_chars // 2
        omitted = len(output) - (keep * 2)
        compressed = (
            output[:keep]
            + f"\n\n... [TRUNCATED {omitted} CHARACTERS TO PRESERVE CONTEXT WINDOW] ...\n\n"
            + output[-keep:]
        )
        logger.warning(f"Tool output compressed from {len(output)} to {len(compressed)} characters.")
        return compressed

    def prune_conversation(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Prunes message history if it exceeds the effective usable context window.
        Always preserves the system message and recent user/assistant turns.
        """
        current_tokens = self.estimate_messages_tokens(messages)
        if current_tokens <= self.effective_usable_context:
            return messages

        logger.warning(
            f"Context usage ({current_tokens} tokens) exceeds effective threshold ({self.effective_usable_context} tokens). Pruning history..."
        )

        # Separate system messages and conversation turns
        system_msgs = [m for m in messages if m.get("role") == "system"]
        chat_msgs = [m for m in messages if m.get("role") != "system"]

        # Keep minimum 4 most recent turns
        min_keep = 4
        while len(chat_msgs) > min_keep:
            total_with_sys = self.estimate_messages_tokens(system_msgs + chat_msgs)
            if total_with_sys <= self.effective_usable_context:
                break
            # Remove oldest user/assistant/tool message
            chat_msgs.pop(0)

        pruned = system_msgs + chat_msgs
        new_tokens = self.estimate_messages_tokens(pruned)
        logger.info(f"Context pruned to {new_tokens} tokens ({len(pruned)} messages).")
        return pruned

    def get_context_metrics(self, current_tokens: int) -> Dict[str, Any]:
        """Provides transparency metrics on current context usage and limits."""
        return {
            "current_tokens": current_tokens,
            "configured_context": self.configured_context,
            "actual_server_context": self.actual_server_context,
            "effective_usable_context": self.effective_usable_context,
            "native_model_context": self.NATIVE_MODEL_CONTEXT,
            "usage_pct": round((current_tokens / self.actual_server_context) * 100, 1),
            "headroom_tokens": max(0, self.effective_usable_context - current_tokens)
        }

