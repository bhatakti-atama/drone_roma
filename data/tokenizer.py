"""256-bin mu-law action tokenizer and ROMA-style interleaved sequence formatter.

Maps 256 discrete bins directly to 256 reserved/unused token IDs in
Qwen2.5-VL-3B-Instruct's existing vocabulary (zero embedding-table resize).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

DEFAULT_TOKENIZER_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "tokenizer.yaml"

SYSTEM_PROMPT = (
    "You are a vision-language-action drone controller. "
    "Output 5-step velocity chunks at 6 Hz in camera frame."
)


def load_tokenizer_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_TOKENIZER_CONFIG
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class MuLawActionTokenizer:
    """Invertible 256-bin mu-law quantizer mapped to Qwen2.5-VL reserved token IDs."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_tokenizer_config()
        self.limits = np.asarray(self.cfg["action_space"]["limits"], dtype=np.float64)
        self.chunk_size = int(self.cfg["action_space"]["chunk_size"])
        self.action_dim = len(self.limits)
        self.num_bins = int(self.cfg["quantization"]["num_bins"])
        self.mu = float(self.cfg["quantization"]["mu"])

        self.token_id_start = int(self.cfg["vocab_mapping"]["token_id_start"])
        self.token_id_end = int(self.cfg["vocab_mapping"]["token_id_end"])
        expected_end = self.token_id_start + self.num_bins - 1
        if self.token_id_end != expected_end:
            raise ValueError(
                f"token_id_end ({self.token_id_end}) must equal "
                f"token_id_start + num_bins - 1 ({expected_end})"
            )

    def encode_to_bins(self, actions: np.ndarray) -> np.ndarray:
        """Quantize (..., 4) continuous actions into integer bins in [0, num_bins - 1]."""
        arr = np.asarray(actions, dtype=np.float64)
        u = np.clip(arr / self.limits, -1.0, 1.0)
        companded = np.sign(u) * np.log1p(self.mu * np.abs(u)) / np.log1p(self.mu)
        bins = np.rint((companded + 1.0) * 0.5 * (self.num_bins - 1)).astype(np.int64)
        return np.clip(bins, 0, self.num_bins - 1)

    def decode_from_bins(self, bins: np.ndarray) -> np.ndarray:
        """Invert integer bins in [0, num_bins - 1] back to continuous (..., 4) actions."""
        b = np.clip(np.asarray(bins, dtype=np.float64), 0, self.num_bins - 1)
        companded = (2.0 * b / (self.num_bins - 1)) - 1.0
        u = np.sign(companded) * (np.expm1(np.abs(companded) * np.log1p(self.mu)) / self.mu)
        return u * self.limits

    def encode_chunk(self, chunk: np.ndarray) -> list[int]:
        """Encode a (chunk_size, 4) action chunk into 20 Qwen vocab token IDs."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.shape != (self.chunk_size, self.action_dim):
            raise ValueError(f"Expected chunk shape {(self.chunk_size, self.action_dim)}, got {arr.shape}")
        bins = self.encode_to_bins(arr).reshape(-1)
        return [int(self.token_id_start + b) for b in bins]

    def decode_chunk(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """Decode 20 Qwen vocab token IDs back into a (chunk_size, 4) float64 array."""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        expected = self.chunk_size * self.action_dim
        if ids.size != expected:
            raise ValueError(f"Expected {expected} action tokens, got {ids.size}")
        if np.any(ids < self.token_id_start) or np.any(ids > self.token_id_end):
            raise ValueError(
                f"Action token IDs out of range [{self.token_id_start}, {self.token_id_end}]"
            )
        bins = (ids - self.token_id_start).reshape(self.chunk_size, self.action_dim)
        return self.decode_from_bins(bins)


def build_interleaved_tokens_and_labels(
    instruction: str,
    steps: list[dict[str, Any]],
    action_tokenizer: MuLawActionTokenizer,
    encode_text: Callable[[str], list[int]],
    vision_placeholder_ids: list[int],
    ignore_index: int = -100,
) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) for a full ROMA-style interleaved episode.

    Cross-entropy loss is computed ONLY on assistant [ACT] spans
    (<think>...</think>, <act> + 20 action tokens + </act>, and <done>).
    System prompt, task instruction, and observation visual tokens are masked (-100).
    """
    input_ids: list[int] = []
    labels: list[int] = []

    def append_masked(ids: list[int]) -> None:
        input_ids.extend(ids)
        labels.extend([ignore_index] * len(ids))

    def append_supervised(ids: list[int]) -> None:
        input_ids.extend(ids)
        labels.extend(ids)

    # 1. System & task header (masked)
    header_ids = encode_text(f"{SYSTEM_PROMPT}\nTask: {instruction}\n")
    append_masked(header_ids)

    # 2. Interleaved [OBS] -> [ACT] turns
    for idx, step in enumerate(steps):
        # Observation visual tokens (masked)
        append_masked(vision_placeholder_ids)

        # Assistant turn (supervised)
        think = step.get("think")
        if think:
            append_supervised(encode_text(f"<think>{think}</think>"))

        append_supervised(encode_text("<act>"))
        act_ids = action_tokenizer.encode_chunk(np.asarray(step["action_chunk"], dtype=np.float64))
        append_supervised(act_ids)
        append_supervised(encode_text("</act>"))

        is_last = idx == len(steps) - 1
        if is_last and step.get("done", False):
            append_supervised(encode_text("<done>"))

    return input_ids, labels
