"""Snowpark connection parameters and session context (USE DATABASE / USE SCHEMA)."""

from __future__ import annotations

from typing import Any

from rag.settings import (
    SNOWFLAKE_ACCOUNT,
    SNOWFLAKE_DATABASE,
    SNOWFLAKE_PASSWORD,
    SNOWFLAKE_ROLE,
    SNOWFLAKE_SCHEMA,
    SNOWFLAKE_USER,
    SNOWFLAKE_WAREHOUSE,
)


def get_snowflake_session_parameters() -> dict[str, Any]:
    """
    Build a dict suitable for Session.builder.configs(...).

    Required env vars: SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD,
    SNOWFLAKE_WAREHOUSE, SNOWFLAKE_DATABASE, SNOWFLAKE_SCHEMA.
    Optional: SNOWFLAKE_ROLE (omit or empty to use Snowflake default).
    """
    missing = [
        name
        for name, val in (
            ("SNOWFLAKE_ACCOUNT", SNOWFLAKE_ACCOUNT),
            ("SNOWFLAKE_USER", SNOWFLAKE_USER),
            ("SNOWFLAKE_PASSWORD", SNOWFLAKE_PASSWORD),
            ("SNOWFLAKE_WAREHOUSE", SNOWFLAKE_WAREHOUSE),
            ("SNOWFLAKE_DATABASE", SNOWFLAKE_DATABASE),
            ("SNOWFLAKE_SCHEMA", SNOWFLAKE_SCHEMA),
        )
        if not (val and str(val).strip())
    ]
    if missing:
        raise ValueError(
            "Set these in your environment or `.env`: " + ", ".join(missing)
        )

    params: dict[str, Any] = {
        "account": SNOWFLAKE_ACCOUNT.strip(),
        "user": SNOWFLAKE_USER.strip(),
        "password": SNOWFLAKE_PASSWORD,
        "warehouse": SNOWFLAKE_WAREHOUSE.strip(),
        "database": SNOWFLAKE_DATABASE.strip(),
        "schema": SNOWFLAKE_SCHEMA.strip(),
    }
    role = (SNOWFLAKE_ROLE or "").strip()
    if role:
        params["role"] = role
    return params


def _quote_sql_identifier(name: str) -> str:
    n = name.strip()
    if not n:
        raise ValueError("Snowflake identifier is empty")
    return '"' + n.replace('"', '""') + '"'


def ensure_session_context(session: Any) -> None:
    """
    Set current database and schema so unqualified objects (e.g. CREATE STAGE, LIST @stage) resolve.
    """
    db = SNOWFLAKE_DATABASE.strip()
    sc = SNOWFLAKE_SCHEMA.strip()
    session.sql(f"USE DATABASE {_quote_sql_identifier(db)}").collect()
    session.sql(f"USE SCHEMA {_quote_sql_identifier(sc)}").collect()


def ensure_internal_stage_sse(session: Any, stage_name: str) -> None:
    """Create an internal stage using **server-side encryption only** (SNOWFLAKE_SSE)"""
    sn = stage_name.strip()
    session.sql(
        f"CREATE STAGE IF NOT EXISTS {sn} ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')"
    ).collect()
