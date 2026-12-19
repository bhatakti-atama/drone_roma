"""Local Gate 1 tests for Phase 3 action/think parser and Wilson CI math."""

from __future__ import annotations

import numpy as np

from data.tokenizer import MuLawActionTokenizer
from eval.parser import parse_generated_step, wilson_ci


def test_parse_valid_think_and_action_chunk() -> None:
    tok = MuLawActionTokenizer()
    expected_chunk = np.tile(np.array([0.25, -0.15, 0.10, 0.0]), (5, 1))
    act_ids = tok.encode_chunk(expected_chunk)

    prefix_text = "<think>Go red pad forward.</think><act>"
    suffix_text = "</act>"
    gen_ids = [ord(c) for c in prefix_text] + act_ids + [ord(c) for c in suffix_text]

    parsed = parse_generated_step(
        gen_ids,
        decode_text=lambda ids: "".join(chr(i) for i in ids),
        action_tok=tok,
    )
    assert not parsed.malformed
    assert parsed.think == "Go red pad forward."
    assert parsed.num_action_tokens == 20
    assert float(np.max(np.abs(parsed.chunk - expected_chunk))) < 0.005


def test_parse_malformed_falls_back_to_zero_hover() -> None:
    tok = MuLawActionTokenizer()
    bad_ids = [ord(c) for c in "<act>oops</act>"]
    parsed = parse_generated_step(
        bad_ids,
        decode_text=lambda ids: "".join(chr(i) for i in ids),
        action_tok=tok,
    )
    assert parsed.malformed
    assert parsed.num_action_tokens == 0
    assert np.allclose(parsed.chunk, 0.0)


def test_wilson_ci_bounds() -> None:
    rate, lo, hi = wilson_ci(24, 30)
    assert abs(rate - 0.80) < 1e-6
    assert 0.60 < lo < rate < hi < 0.95
