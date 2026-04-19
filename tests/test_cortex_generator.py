from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag.generation.cortex_generator import generate_completion


def _patch_session(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake_session = MagicMock()
    fake_session.close = MagicMock()
    mock_builder = MagicMock()
    mock_builder.configs.return_value.create.return_value = fake_session
    mock_session_cls = MagicMock()
    mock_session_cls.builder = mock_builder
    monkeypatch.setattr("rag.generation.cortex_generator.Session", mock_session_cls)
    monkeypatch.setattr(
        "rag.generation.cortex_generator.get_snowflake_session_parameters",
        lambda: {
            "account": "a",
            "user": "u",
            "password": "p",
            "warehouse": "w",
            "database": "d",
            "schema": "s",
        },
    )
    return fake_session


def test_generate_completion_requires_prompt() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        generate_completion("   ")


def test_generate_completion_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _patch_session(monkeypatch)

    class Row:
        def __getitem__(self, i: int) -> str:
            return "Hello from Cortex"

    fake.sql.return_value.collect.return_value = [Row()]

    out = generate_completion("What is RAG?")
    assert out == "Hello from Cortex"
    calls = [c[0][0] for c in fake.sql.call_args_list if c[0]]
    assert any("AI_COMPLETE" in str(s) for s in calls)
    fake.close.assert_called_once()
