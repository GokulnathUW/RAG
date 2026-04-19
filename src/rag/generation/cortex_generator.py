"""Text generation via Snowflake Cortex AI_COMPLETE."""

from __future__ import annotations

from snowflake.snowpark import Session

from rag.settings import (
    CORTEX_COMPLETE_MAX_TOKENS,
    CORTEX_COMPLETE_MODEL,
    CORTEX_COMPLETE_TEMPERATURE,
)
from rag.snowflake_session import ensure_session_context, get_snowflake_session_parameters


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def generate_completion(
    prompt: str,
    *,
    session: Session | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """
    Run AI_COMPLETE on a single text prompt (no chat role dicts).

    Opens a Snowpark session when session is omitted.
    """
    text = prompt.strip()
    if not text:
        raise ValueError("prompt must be non-empty")

    m = (model or CORTEX_COMPLETE_MODEL).strip()
    temp = CORTEX_COMPLETE_TEMPERATURE if temperature is None else float(temperature)
    max_tok = CORTEX_COMPLETE_MAX_TOKENS if max_tokens is None else int(max_tokens)

    owns = session is None
    sess = session or Session.builder.configs(get_snowflake_session_parameters()).create()
    try:
        ensure_session_context(sess)
        model_sql = _sql_str(m)
        prompt_sql = _sql_str(text)
        sql = f"""
        SELECT AI_COMPLETE(
          {model_sql},
          {prompt_sql},
          OBJECT_CONSTRUCT(
            'temperature', {temp},
            'max_tokens', {max_tok}
          )
        ) AS completion
        """
        rows = sess.sql(sql).collect() or []
        if not rows:
            return ""
        raw = rows[0][0]
        if raw is None:
            return ""
        return str(raw).strip()
    finally:
        if owns:
            sess.close()
