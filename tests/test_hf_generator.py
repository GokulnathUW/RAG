from __future__ import annotations

import pytest

from rag.generation.hf_generator import _messages_to_prompt_string, _resolve_device, generate_completion


def test_generate_completion_requires_messages() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        generate_completion([])


def test_messages_fallback_prompt_includes_roles() -> None:
    s = _messages_to_prompt_string(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello?"},
        ]
    )
    assert "SYSTEM" in s and "USER" in s and "ASSISTANT" in s


def test_resolve_device_cpu() -> None:
    assert _resolve_device("cpu") == "cpu"


def test_resolve_device_invalid() -> None:
    with pytest.raises(ValueError):
        _resolve_device("mps")
