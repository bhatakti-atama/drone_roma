"""Pure-Python action/think stream parser and Wilson CI statistics for Phase 3 eval."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from data.tokenizer import MuLawActionTokenizer

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class ParsedStep:
    chunk: np.ndarray  # (5, 4) float64 velocity chunk
    think: str | None
    malformed: bool
    num_action_tokens: int


def parse_generated_step(
    gen_ids: list[int],
    decode_text: Any,
    action_tok: MuLawActionTokenizer,
) -> ParsedStep:
    """Extract optional <think> text and 20 mu-law action IDs from a generated step.

    On any malformed output (< 20 action tokens), safely falls back to zero velocity (hover).
    """
    s_id = action_tok.token_id_start
    e_id = action_tok.token_id_end
    expected = action_tok.chunk_size * action_tok.action_dim

    act_ids = [int(t) for t in gen_ids if s_id <= int(t) <= e_id]
    text_ids = [int(t) for t in gen_ids if not (s_id <= int(t) <= e_id)]

    think: str | None = None
    if text_ids:
        decoded = str(decode_text(text_ids))
        m = _THINK_RE.search(decoded)
        if m:
            think = m.group(1).strip()

    if len(act_ids) < expected:
        return ParsedStep(
            chunk=np.zeros((action_tok.chunk_size, action_tok.action_dim), dtype=np.float64),
            think=think,
            malformed=True,
            num_action_tokens=len(act_ids),
        )

    chunk = action_tok.decode_chunk(act_ids[:expected])
    if not np.all(np.isfinite(chunk)):
        return ParsedStep(
            chunk=np.zeros((action_tok.chunk_size, action_tok.action_dim), dtype=np.float64),
            think=think,
            malformed=True,
            num_action_tokens=len(act_ids),
        )

    return ParsedStep(
        chunk=chunk,
        think=think,
        malformed=False,
        num_action_tokens=len(act_ids),
    )


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (rate, lower_95, upper_95) using the Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)
