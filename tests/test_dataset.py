"""Phase 2 Gate 1 verification: DroneEpisodeDataset resize, 84-token alignment, and collator."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data.dataset import DroneEpisodeCollator, DroneEpisodeDataset
from data.tokenizer import MuLawActionTokenizer


class _MockImageProcessor:
    merge_size = 2

    def __call__(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, Any]:
        # Verify exact 336x196 RGB input (14x24 patches of 14x14 -> 84 merged tokens/frame)
        for im in images:
            assert im.size == (336, 196), f"Expected (336, 196), got {im.size}"
            assert im.mode == "RGB"
        n = len(images)
        grid = np.tile(np.array([[1, 14, 24]], dtype=np.int64), (n, 1))
        pixels = np.zeros((n * 14 * 24, 1176), dtype=np.float32)
        return {"pixel_values": pixels, "image_grid_thw": grid}


class _MockTextTokenizer:
    pad_token_id = 151643

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|image_pad|>": 151655}[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


class _MockProcessor:
    def __init__(self) -> None:
        self.image_processor = _MockImageProcessor()
        self.tokenizer = _MockTextTokenizer()


def _make_mini_dataset(root: Path) -> Path:
    shards = root / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    shard_path = shards / "shard_0000.tar"

    records = []
    with tarfile.open(shard_path, "w") as tar:
        for ep_id, num_steps in ((0, 3), (1, 5)):
            ep_key = f"ep_{ep_id:06d}"
            steps = []
            for s in range(num_steps):
                steps.append(
                    {
                        "step": s,
                        "time_s": round(s / 6.0, 5),
                        "pos": [0.0, 0.0, 0.5],
                        "vel": [0.0, 0.0, 0.0],
                        "action_chunk": np.zeros((5, 4)).tolist(),
                        "think": "Go red pad." if s == 0 else None,
                        "done": s == num_steps - 1,
                    }
                )
                img = Image.fromarray(np.full((252, 448, 3), 120, dtype=np.uint8))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=92, subsampling=0)
                jb = buf.getvalue()
                fi = tarfile.TarInfo(name=f"{ep_key}_t{s:03d}.jpg")
                fi.size = len(jb)
                tar.addfile(fi, io.BytesIO(jb))

            payload = {
                "episode_id": ep_id,
                "seed": 42 + ep_id,
                "split": "train",
                "task_type": "go_to_pad",
                "instruction": "Fly to the red pad.",
                "target_colors": ["red"],
                "num_steps": num_steps,
                "perturbed": False,
                "dr_info": {},
                "steps": steps,
            }
            pb = json.dumps(payload).encode("utf-8")
            ji = tarfile.TarInfo(name=f"{ep_key}.json")
            ji.size = len(pb)
            tar.addfile(ji, io.BytesIO(pb))
            records.append(
                {
                    "episode_id": ep_id,
                    "shard": "shard_0000.tar",
                    "split": "train",
                    "task_type": "go_to_pad",
                    "instruction": "Fly to the red pad.",
                    "num_steps": num_steps,
                    "num_thinks": 1,
                    "perturbed": False,
                    "seed": 42 + ep_id,
                    "succeeded": True,
                }
            )

    pq.write_table(pa.Table.from_pylist(records), root / "episodes.parquet")
    return root


def test_episode_dataset_and_collator(tmp_path: Path) -> None:
    data_dir = _make_mini_dataset(tmp_path / "mini_v1")
    proc = _MockProcessor()
    act_tok = MuLawActionTokenizer()

    ds = DroneEpisodeDataset(
        data_dir=data_dir,
        split="train",
        processor=proc,
        action_tokenizer=act_tok,
        train_width=336,
        train_height=196,
    )
    assert len(ds) == 2

    ep0 = ds[0]  # 3 steps
    ep1 = ds[1]  # 5 steps
    assert ep0["tokens_per_frame"] == 84
    assert ep0["image_grid_thw"].shape == (3, 3)

    # Exact 3 * 84 = 252 image_pad tokens, all masked (-100)
    img_pad_mask = ep0["input_ids"] == 151655
    assert int(img_pad_mask.sum()) == 3 * 84
    assert np.all(ep0["labels"][img_pad_mask] == -100)

    # Exact 3 * 20 = 60 action tokens, all supervised
    act_mask = (ep0["input_ids"] >= act_tok.token_id_start) & (
        ep0["input_ids"] <= act_tok.token_id_end
    )
    assert int(act_mask.sum()) == 3 * 20
    assert np.all(ep0["labels"][act_mask] == ep0["input_ids"][act_mask])

    # Collator batch_size=1 and batch_size=2
    collator = DroneEpisodeCollator(pad_token_id=151643)
    b1 = collator([ep0])
    assert b1["input_ids"].shape == (1, len(ep0["input_ids"]))

    b2 = collator([ep0, ep1])
    assert b2["input_ids"].shape == (2, len(ep1["input_ids"]))
    assert b2["image_grid_thw"].shape == (3 + 5, 3)
    # Padded tail of ep0 must have attention_mask==0 and label==-100
    pad_len = len(ep1["input_ids"]) - len(ep0["input_ids"])
    assert np.all(b2["attention_mask"][0, -pad_len:] == 0)
    assert np.all(b2["labels"][0, -pad_len:] == -100)
