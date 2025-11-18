import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from langchain_openai import ChatOpenAI

PRIMARY_MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o")
SUPPORT_MODEL_NAME = os.getenv("OPENAI_SUPPORT_MODEL", os.getenv("OPENAI_BUDGET_MODEL", "gpt-4o-mini"))


def _build_client(model_name: str) -> ChatOpenAI:
    """Create a chat client with a consistent temperature."""
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    return ChatOpenAI(model=model_name, temperature=temperature)


generation_model = _build_client(PRIMARY_MODEL_NAME)
support_model = _build_client(SUPPORT_MODEL_NAME)


@dataclass
class UsageDetails:
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: List[UsageDetails] = field(default_factory=list)

    def add(self, model_name: str, token_usage: Dict[str, int]) -> None:
        prompt = int(token_usage.get("prompt_tokens") or token_usage.get("prompt_token_count") or 0)
        completion = int(token_usage.get("completion_tokens") or token_usage.get("completion_token_count") or 0)
        total = int(token_usage.get("total_tokens") or (prompt + completion))
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.calls.append(
            UsageDetails(
                model=model_name,
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
            )
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


_current_tracker: Optional[UsageStats] = None


@contextmanager
def track_usage():
    """Context manager that tracks OpenAI token consumption across model calls."""
    global _current_tracker
    prev_tracker = _current_tracker
    tracker = UsageStats()
    _current_tracker = tracker
    try:
        yield tracker
    finally:
        _current_tracker = prev_tracker


def record_usage(message, model_client: ChatOpenAI) -> None:
    """Record token usage for a model invocation if tracking is active."""
    if _current_tracker is None or message is None:
        return
    metadata = getattr(message, "response_metadata", {}) or {}
    token_usage = metadata.get("token_usage") or metadata.get("usage")
    if not token_usage:
        return
    model_name = getattr(model_client, "model", getattr(model_client, "model_name", "unknown"))
    _current_tracker.add(model_name, token_usage)
