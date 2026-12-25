"""Local unit test for anti-copycat 2-frame + <think>-memory DroneWindowDataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data.dataset import DroneEpisodeCollator
from data.tokenizer import MuLawActionTokenizer
from data.window_dataset import DroneWindowDataset, apply_consistent_visual_aug, extract_memory_milestone
from PIL import Image
from tests.test_dataset import _MockProcessor, _make_mini_dataset


def test_memory_milestone_strips_stale_directions() -> None:
    assert extract_memory_milestone("Go red pad forward-right.") is None
    assert extract_memory_milestone("Box blocks blue; detour right.") is None
    assert extract_memory_milestone("Drifted left; correcting right.") is None
    assert extract_memory_milestone("Red done; go blue right.") == "Red pad done."
    assert extract_memory_milestone("Cleared box; head to green pad.") == "Cleared box."
    assert extract_memory_milestone("Over blue pad; holding hover.") == "Over blue pad."


def test_window_dataset_has_no_past_actions_and_two_frames(tmp_path: Path) -> None:
    data_dir = _make_mini_dataset(tmp_path / "mini_win")
    proc = _MockProcessor()
    act_tok = MuLawActionTokenizer()

    ds = DroneWindowDataset(
        data_dir=data_dir,
        split="train",
        processor=proc,
        action_tokenizer=act_tok,
        cruise_keep_prob=1.0,
    )
    assert len(ds) == 8  # 3 steps + 5 steps

    item = ds[2]  # Step 2 of ep0 (after step 0 had <think>)
    assert item["image_grid_thw"].shape == (2, 3)  # Exactly 2 frames (t-1, t)

    # Exactly 2 * 84 = 168 masked image_pad tokens
    img_pad_mask = item["input_ids"] == 151655
    assert int(img_pad_mask.sum()) == 2 * 84
    assert np.all(item["labels"][img_pad_mask] == -100)

    # Exactly 20 action tokens total (ONLY in supervised target, ZERO in prompt -> no copycat!)
    act_mask = (item["input_ids"] >= act_tok.token_id_start) & (
        item["input_ids"] <= act_tok.token_id_end
    )
    assert int(act_mask.sum()) == 20
    assert np.all(item["labels"][act_mask] == item["input_ids"][act_mask])

    # Collator batch_size=2 works cleanly
    collator = DroneEpisodeCollator(pad_token_id=151643)
    batch = collator([ds[0], ds[2]])
    assert batch["input_ids"].shape[0] == 2
    assert batch["image_grid_thw"].shape == (4, 3)


def test_consistent_visual_aug_preserves_shape_and_pair_consistency() -> None:
    im = Image.fromarray(np.full((196, 336, 3), 140, dtype=np.uint8))
    rng = np.random.default_rng(123)
    out0, out1 = apply_consistent_visual_aug([im, im.copy()], rng)
    assert out0.size == (336, 196)
    assert out1.size == (336, 196)
    # Identical inputs must receive identical augmentation across the 2-frame pair
    assert np.array_equal(np.asarray(out0), np.asarray(out1))
