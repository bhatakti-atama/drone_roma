"""PyTorch Dataset and Collator for ROMA-style interleaved Qwen2.5-VL-3B SFT.

Uses zero-unpack byte-offset indexing directly into WebDataset .tar shards
(0.5 s startup, zero 150k-file inode overhead, multiprocessing-safe per-worker file handles).
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from data.tokenizer import MuLawActionTokenizer, build_interleaved_tokens_and_labels

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # Allows running local Gate 1 tests without installing torch on CPU-only dev box
    torch = None

    class _TorchDataset:  # type: ignore[no-redef]
        pass


def _build_tar_offset_index(
    shards_dir: Path,
    needed_shards: set[str],
) -> dict[str, dict[str, tuple[int, int]]]:
    """Scan tar headers for needed shards and return shard -> {member_name: (offset_data, size)}."""
    index: dict[str, dict[str, tuple[int, int]]] = {}
    for shard_name in sorted(needed_shards):
        spath = shards_dir / shard_name
        if not spath.exists():
            raise FileNotFoundError(f"Missing shard: {spath}")
        members_map: dict[str, tuple[int, int]] = {}
        with tarfile.open(spath, "r") as tar:
            for m in tar.getmembers():
                if m.isfile():
                    members_map[m.name] = (int(m.offset_data), int(m.size))
        index[shard_name] = members_map
    return index


class DroneEpisodeDataset(_TorchDataset):
    """Loads full multi-image Drone ROMA episodes directly from WebDataset .tar shards."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        processor: Any,
        action_tokenizer: MuLawActionTokenizer,
        train_width: int = 336,
        train_height: int = 196,
        max_episodes: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.shards_dir = self.data_dir / "shards"
        self.split = split
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.action_tokenizer = action_tokenizer
        self.train_width = int(train_width)
        self.train_height = int(train_height)

        # Resolve Qwen2.5-VL special vision token IDs once
        self.vision_start_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_start|>"))
        self.image_pad_id = int(self.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        self.vision_end_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_end|>"))

        parquet_path = self.data_dir / "episodes.parquet"
        table = pq.read_table(parquet_path)
        rows = [r for r in table.to_pylist() if r["split"] == split]
        rows.sort(key=lambda r: int(r["episode_id"]))
        if max_episodes is not None:
            rows = rows[: int(max_episodes)]
        if not rows:
            raise ValueError(f"No episodes found for split='{split}' in {parquet_path}")
        self.rows = rows

        needed_shards = {str(r["shard"]) for r in self.rows}
        self._tar_index = _build_tar_offset_index(self.shards_dir, needed_shards)
        # Lazily opened per worker process so DataLoader multiprocessing is fork/spawn safe
        self._handles: dict[str, BinaryIO] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _read_member(self, shard_name: str, member_name: str) -> bytes:
        fh = self._handles.get(shard_name)
        if fh is None:
            fh = (self.shards_dir / shard_name).open("rb")
            self._handles[shard_name] = fh
        offset, size = self._tar_index[shard_name][member_name]
        fh.seek(offset)
        return fh.read(size)

    def _encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        ep_id = int(row["episode_id"])
        shard_name = str(row["shard"])
        ep_key = f"ep_{ep_id:06d}"

        ep = json.loads(self._read_member(shard_name, f"{ep_key}.json").decode("utf-8"))
        steps = ep["steps"]

        # Load and resize all frames to (train_width, train_height) — NO horizontal flips!
        frames: list[Image.Image] = []
        for s_idx in range(len(steps)):
            jpg_bytes = self._read_member(shard_name, f"{ep_key}_t{s_idx:03d}.jpg")
            with Image.open(io.BytesIO(jpg_bytes)) as im:
                rgb = im.convert("RGB")
                if rgb.size != (self.train_width, self.train_height):
                    rgb = rgb.resize((self.train_width, self.train_height), Image.Resampling.BILINEAR)
                frames.append(rgb)

        # Process all episode images in one call -> pixel_values & image_grid_thw
        vision_inputs = self.processor.image_processor(images=frames, return_tensors="pt")
        pixel_values = vision_inputs["pixel_values"]
        image_grid_thw = vision_inputs["image_grid_thw"]

        # Compute exact merged visual tokens per frame from image_grid_thw: (t * h * w) // merge_size^2
        merge_sq = int(getattr(self.processor.image_processor, "merge_size", 2)) ** 2
        grid0 = image_grid_thw[0]
        tokens_per_frame = int(int(grid0[0]) * int(grid0[1]) * int(grid0[2])) // merge_sq

        vision_placeholder_ids = (
            [self.vision_start_id] + [self.image_pad_id] * tokens_per_frame + [self.vision_end_id]
        )

        input_ids_list, labels_list = build_interleaved_tokens_and_labels(
            instruction=ep["instruction"],
            steps=steps,
            action_tokenizer=self.action_tokenizer,
            encode_text=self._encode_text,
            vision_placeholder_ids=vision_placeholder_ids,
        )

        if torch is not None:
            input_ids = torch.tensor(input_ids_list, dtype=torch.long)
            labels = torch.tensor(labels_list, dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
        else:
            input_ids = np.asarray(input_ids_list, dtype=np.int64)
            labels = np.asarray(labels_list, dtype=np.int64)
            attention_mask = np.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "episode_id": ep_id,
            "task_type": ep["task_type"],
            "tokens_per_frame": tokens_per_frame,
        }


class DroneEpisodeCollator:
    """Collates variable-length multi-image episodes for Qwen2_5_VLForConditionalGeneration."""

    def __init__(self, pad_token_id: int, ignore_index: int = -100) -> None:
        self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(ignore_index)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if len(batch) == 1:
            item = batch[0]
            if torch is not None:
                return {
                    "input_ids": item["input_ids"].unsqueeze(0),
                    "labels": item["labels"].unsqueeze(0),
                    "attention_mask": item["attention_mask"].unsqueeze(0),
                    "pixel_values": item["pixel_values"],
                    "image_grid_thw": item["image_grid_thw"],
                }
            return {
                "input_ids": item["input_ids"][None, :],
                "labels": item["labels"][None, :],
                "attention_mask": item["attention_mask"][None, :],
                "pixel_values": item["pixel_values"],
                "image_grid_thw": item["image_grid_thw"],
            }

        max_len = max(len(x["input_ids"]) for x in batch)
        if torch is not None:
            input_ids = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch), max_len), self.ignore_index, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
            for i, x in enumerate(batch):
                n = len(x["input_ids"])
                input_ids[i, :n] = x["input_ids"]
                labels[i, :n] = x["labels"]
                attention_mask[i, :n] = x["attention_mask"]
            pixel_values = torch.cat([x["pixel_values"] for x in batch], dim=0)
            image_grid_thw = torch.cat([x["image_grid_thw"] for x in batch], dim=0)
        else:
            input_ids = np.full((len(batch), max_len), self.pad_token_id, dtype=np.int64)
            labels = np.full((len(batch), max_len), self.ignore_index, dtype=np.int64)
            attention_mask = np.zeros((len(batch), max_len), dtype=np.int64)
            for i, x in enumerate(batch):
                n = len(x["input_ids"])
                input_ids[i, :n] = x["input_ids"]
                labels[i, :n] = x["labels"]
                attention_mask[i, :n] = x["attention_mask"]
            pixel_values = np.concatenate([x["pixel_values"] for x in batch], axis=0)
            image_grid_thw = np.concatenate([x["image_grid_thw"] for x in batch], axis=0)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
