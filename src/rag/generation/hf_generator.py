"""Local text generation via Hugging Face Transformers (for full-pipeline testing without OpenAI)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.settings import (
    HF_GENERATOR_DEVICE,
    HF_GENERATOR_MAX_NEW_TOKENS,
    HF_GENERATOR_MODEL,
    HF_GENERATOR_TEMPERATURE,
)

logger = logging.getLogger(__name__)

RoleMessage = dict[str, str]


def _resolve_device(explicit: str | None = None) -> str:
    raw = (explicit or HF_GENERATOR_DEVICE).strip().lower()
    if raw == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if raw in ("cpu", "cuda"):
        return raw
    raise ValueError(f"Unsupported HF_GENERATOR_DEVICE: {HF_GENERATOR_DEVICE!r} (use auto, cpu, cuda)")


def _messages_to_prompt_string(messages: list[RoleMessage]) -> str:
    """Fallback when the tokenizer has no ``chat_template``."""
    blocks: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        blocks.append(f"### {role.upper()}\n{content}\n")
    blocks.append("### ASSISTANT\n")
    return "\n".join(blocks)


def _max_context_length(model: Any, tokenizer: Any) -> int:
    """Upper bound on prompt + completion length (tokens)."""
    n = getattr(model.config, "max_position_embeddings", None) or getattr(
        model.config, "n_positions", None
    )
    if n is None:
        n = 2048
    n = int(n)
    t = getattr(tokenizer, "model_max_length", None)
    # Tokenizers often set a huge sentinel; only cap when sensible.
    if t is not None and t < 1_000_000:
        n = min(n, int(t))
    return max(n, 1)


def _tensor2d_ids(x: Any, device: torch.device) -> torch.Tensor:
    """Normalize tokenizer outputs to a ``(1, seq)`` tensor on ``device``."""
    if isinstance(x, torch.Tensor):
        t = x
    else:
        # ``apply_chat_template(..., return_tensors='pt')`` may return ``BatchEncoding``.
        t = x["input_ids"]
    if t.dim() == 1:
        t = t.unsqueeze(0)
    return t.to(device)


def _build_chat_input_ids(
    tokenizer: Any,
    messages: list[RoleMessage],
    device: torch.device,
) -> torch.Tensor:
    if getattr(tokenizer, "chat_template", None):
        raw = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        return _tensor2d_ids(raw, device)
    prompt = _messages_to_prompt_string(messages)
    enc = tokenizer(prompt, return_tensors="pt")
    return _tensor2d_ids(enc, device)


@lru_cache(maxsize=4)
def _load_model_and_tokenizer(model_id: str, device_key: str) -> tuple[Any, Any]:
    """Load tokenizer + causal LM (cached per model id + device)."""
    logger.info("Loading HF generator model %s on %s", model_id, device_key)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if device_key == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
    )
    device = torch.device(device_key)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def generate_completion(
    messages: list[RoleMessage],
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    device: str | None = None,
    model_id: str | None = None,
) -> str:
    """
    Run causal LM generation on OpenAI-style chat ``messages`` (e.g. from ``build_chat_messages``).

    Returns the assistant reply text (decoded new tokens only).
    """
    if not messages:
        raise ValueError("messages must be non-empty")

    mid = model_id or HF_GENERATOR_MODEL
    dev = _resolve_device(device)
    tokenizer, model = _load_model_and_tokenizer(mid, dev)
    torch_device = next(model.parameters()).device

    max_new = max_new_tokens if max_new_tokens is not None else HF_GENERATOR_MAX_NEW_TOKENS
    temp = HF_GENERATOR_TEMPERATURE if temperature is None else temperature

    input_ids = _build_chat_input_ids(tokenizer, messages, torch_device)
    prompt_len = int(input_ids.shape[1])
    # Prompt is unpadded contiguous tokens; explicit mask avoids ambiguity when pad_id == eos_id.
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    max_pos = _max_context_length(model, tokenizer)
    # Ensure prompt + max_new_tokens <= max_pos (truncate prompt from the left if needed).
    max_new_eff = max(1, min(max_new, max_pos - 1))
    max_prompt = max_pos - max_new_eff
    if prompt_len > max_prompt:
        logger.warning(
            "Truncating prompt from %s to %s tokens (model context=%s, max_new_tokens=%s).",
            prompt_len,
            max_prompt,
            max_pos,
            max_new_eff,
        )
        input_ids = input_ids[:, -max_prompt:]
        attention_mask = attention_mask[:, -max_prompt:]
        prompt_len = int(input_ids.shape[1])
    if prompt_len + max_new_eff > max_pos:
        max_new_eff = max(1, max_pos - prompt_len)

    gen_kwargs: dict[str, Any] = dict(
        attention_mask=attention_mask,
        max_new_tokens=max_new_eff,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temp > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temp)
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        outputs = model.generate(input_ids, **gen_kwargs)

    new_tokens = outputs[0, prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text
