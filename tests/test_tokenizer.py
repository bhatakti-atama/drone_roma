"""Checkpoint 4 verification: 256-bin mu-law round-trip accuracy and loss masking."""

from __future__ import annotations

import numpy as np

from data.tokenizer import (
    MuLawActionTokenizer,
    build_interleaved_tokens_and_labels,
)


def test_mulaw_roundtrip_accuracy() -> None:
    tok = MuLawActionTokenizer()
    rng = np.random.default_rng(42)

    # Test 1,000 random chunks across full range + near-zero hover regime
    chunks = rng.uniform(-1.0, 1.0, size=(1000, 5, 4)) * tok.limits
    max_err = 0.0
    for ch in chunks:
        ids = tok.encode_chunk(ch)
        assert len(ids) == 20
        assert all(tok.token_id_start <= i <= tok.token_id_end for i in ids)
        rec = tok.decode_chunk(ids)
        max_err = max(max_err, float(np.max(np.abs(rec - ch))))

    assert max_err < 0.005, f"Max mu-law reconstruction error {max_err:.5f} m/s >= 0.005"

    # Hover precision near zero velocity must be sub-millimeter/s
    near_zero = rng.uniform(-0.05, 0.05, size=(200, 5, 4)) * tok.limits
    hover_err = max(
        float(np.max(np.abs(tok.decode_chunk(tok.encode_chunk(ch)) - ch))) for ch in near_zero
    )
    assert hover_err < 0.001, f"Near-zero hover precision {hover_err:.5f} m/s >= 0.001"


def test_interleaved_loss_masking() -> None:
    tok = MuLawActionTokenizer()

    # Deterministic mock text encoder (maps each char to ASCII ID < 1000)
    def mock_encode(s: str) -> list[int]:
        return [ord(c) for c in s]

    vision_ids = [99900] + [99901] * 84 + [99902]  # 86 visual tokens
    steps = [
        {"action_chunk": np.zeros((5, 4)), "think": "Go red pad forward.", "done": False},
        {"action_chunk": np.ones((5, 4)) * 0.2, "think": None, "done": True},
    ]

    input_ids, labels = build_interleaved_tokens_and_labels(
        instruction="Fly to the red pad.",
        steps=steps,
        action_tokenizer=tok,
        encode_text=mock_encode,
        vision_placeholder_ids=vision_ids,
    )

    assert len(input_ids) == len(labels)
    # Every visual token must be masked (-100)
    for tid, lbl in zip(input_ids, labels):
        if tid in (99900, 99901, 99902):
            assert lbl == -100
        if tok.token_id_start <= tid <= tok.token_id_end:
            assert lbl == tid

    # Exactly 40 action tokens (2 steps * 20 tokens) must be supervised
    supervised_action_tokens = [
        lbl for lbl in labels if tok.token_id_start <= lbl <= tok.token_id_end
    ]
    assert len(supervised_action_tokens) == 40
