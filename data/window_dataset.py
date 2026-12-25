"""2-frame + <think> Memory (action-free) PyTorch Dataset for anti-copycat VLA training.

Prompt format (100% identical between training and closed-loop eval):
  [MASKED]  SYSTEM_PROMPT + Task + Memory (past <think> spans) + frame_{t-1} + frame_t
  [TARGET]  [optional <think>...</think>]<act>[20 action IDs]</act>[optional <done>]

Eliminates the copycat shortcut (no past <act> tokens in prompt) and bounds
context length to ~215 tokens for real-time 6 Hz inference (~100-140 ms/step).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageEnhance, ImageFilter

from data.dataset import _build_tar_offset_index
from data.tokenizer import SYSTEM_PROMPT, MuLawActionTokenizer

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    torch = None

    class _TorchDataset:  # type: ignore[no-redef]
        pass


def extract_memory_milestone(think: str | None) -> str | None:
    """Keep ONLY non-directional sub-goal/obstacle milestones in Memory:.

    Strips directional phrases like 'Go red pad forward-right.' or 'Drifted left;'
    so the policy never obeys stale directions after passing a pad.
    """
    if not think:
        return None
    t = think.strip()
    low = t.lower()
    if " done;" in low:
        prefix = t.split(";", 1)[0].strip()  # e.g. "Red done"
        color = prefix.split()[0].capitalize()
        return f"{color} pad done."
    if low.startswith("cleared box"):
        return "Cleared box."
    if low.startswith("over "):
        prefix = t.split(";", 1)[0].strip()  # e.g. "Over blue pad"
        return f"{prefix}."
    return None


def build_window_prompt_ids(
    instruction: str,
    past_milestones: list[str],
    encode_text: Callable[[str], list[int]],
    vision_placeholder_ids: list[int],
) -> list[int]:
    """Build exact masked prompt token IDs for a 2-frame + milestone-Memory step."""
    mem_str = " | ".join(past_milestones[-3:]) if past_milestones else "None"
    header = f"{SYSTEM_PROMPT}\nTask: {instruction}\nMemory: {mem_str}\n"
    return encode_text(header) + vision_placeholder_ids + vision_placeholder_ids


def build_window_target_ids(
    action_chunk: np.ndarray,
    think: str | None,
    done: bool,
    action_tokenizer: MuLawActionTokenizer,
    encode_text: Callable[[str], list[int]],
) -> list[int]:
    """Build exact supervised target token IDs for one 6 Hz step."""
    target: list[int] = []
    if think:
        target.extend(encode_text(f"<think>{think}</think>"))
    target.extend(encode_text("<act>"))
    target.extend(action_tokenizer.encode_chunk(action_chunk))
    target.extend(encode_text("</act>"))
    if done:
        target.extend(encode_text("<done>"))
    return target


def apply_consistent_visual_aug(
    frames: list[Image.Image],
    rng: np.random.Generator,
) -> list[Image.Image]:
    """Apply identical real-webcam visual augmentations to a 2-frame window.

    Keeps brightness, contrast, color/white-balance, blur, and slight crop
    identical across (frame_{t-1}, frame_t) so inter-frame motion cues stay exact.
    """
    b_fac = float(rng.uniform(0.75, 1.25))
    c_fac = float(rng.uniform(0.80, 1.25))
    s_fac = float(rng.uniform(0.80, 1.25))
    # Subtle warm/cool white-balance channel gains
    r_gain = float(rng.uniform(0.92, 1.08))
    g_gain = float(rng.uniform(0.95, 1.05))
    b_gain = float(rng.uniform(0.92, 1.08))
    do_blur = float(rng.random()) < 0.30
    blur_r = float(rng.uniform(0.4, 1.1)) if do_blur else 0.0
    do_jpeg = float(rng.random()) < 0.35
    jpeg_q = int(rng.integers(55, 88)) if do_jpeg else 92
    do_crop = float(rng.random()) < 0.40
    crop_frac = float(rng.uniform(0.01, 0.035)) if do_crop else 0.0
    crop_ox = float(rng.uniform(0.0, 1.0)) if do_crop else 0.5
    crop_oy = float(rng.uniform(0.0, 1.0)) if do_crop else 0.5

    out: list[Image.Image] = []
    for im in frames:
        w, h = im.size
        aug = im
        if do_crop:
            dx = int(round(w * crop_frac))
            dy = int(round(h * crop_frac))
            x0 = int(round(dx * crop_ox))
            y0 = int(round(dy * crop_oy))
            aug = aug.crop((x0, y0, w - (dx - x0), h - (dy - y0))).resize(
                (w, h), Image.Resampling.BILINEAR
            )
        aug = ImageEnhance.Brightness(aug).enhance(b_fac)
        aug = ImageEnhance.Contrast(aug).enhance(c_fac)
        aug = ImageEnhance.Color(aug).enhance(s_fac)

        arr = np.asarray(aug, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * r_gain, 0.0, 255.0)
        arr[..., 1] = np.clip(arr[..., 1] * g_gain, 0.0, 255.0)
        arr[..., 2] = np.clip(arr[..., 2] * b_gain, 0.0, 255.0)
        aug = Image.fromarray(arr.astype(np.uint8))

        if do_blur:
            aug = aug.filter(ImageFilter.GaussianBlur(radius=blur_r))
        if do_jpeg:
            buf = io.BytesIO()
            aug.save(buf, format="JPEG", quality=jpeg_q)
            buf.seek(0)
            with Image.open(buf) as reloaded:
                aug = reloaded.convert("RGB")
        out.append(aug)
    return out


class DroneWindowDataset(_TorchDataset):
    """Stratified 2-frame + <think>-memory dataset backed by zero-unpack WebDataset tars."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        processor: Any,
        action_tokenizer: MuLawActionTokenizer,
        train_width: int = 336,
        train_height: int = 196,
        cruise_keep_prob: float = 0.25,
        milestone_repeat: int = 1,
        visual_aug: bool = False,
        max_episodes: int | None = None,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.shards_dir = self.data_dir / "shards"
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.action_tokenizer = action_tokenizer
        self.train_width = int(train_width)
        self.train_height = int(train_height)
        self.visual_aug = bool(visual_aug)
        self._aug_rng = np.random.default_rng(seed + 997)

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

        needed_shards = {str(r["shard"]) for r in rows}
        self._tar_index = _build_tar_offset_index(self.shards_dir, needed_shards)
        self._handles: dict[str, BinaryIO] = {}

        # Build lightweight in-memory index of stratified (episode, step_idx) samples
        rng = np.random.default_rng(seed)
        self.samples: list[dict[str, Any]] = []

        for r in rows:
            ep_id = int(r["episode_id"])
            shard_name = str(r["shard"])
            ep_key = f"ep_{ep_id:06d}"
            ep = json.loads(self._read_member(shard_name, f"{ep_key}.json").decode("utf-8"))
            steps = ep["steps"]
            n_steps = len(steps)

            past_milestones: list[str] = []
            for s_idx, s in enumerate(steps):
                chunk = np.asarray(s["action_chunk"], dtype=np.float64)
                speed_xy = float(np.linalg.norm(chunk[0, :2]))
                ms = extract_memory_milestone(s.get("think"))
                is_transition = ms is not None and not ms.startswith("Over ")
                is_critical = (
                    s_idx == 0
                    or s.get("think") is not None
                    or speed_xy < 0.35  # Braking, hovering, or turning around obstacle
                    or s_idx >= n_steps - 8  # Final approach & hover dwell
                )
                step_past_ms = (
                    list(s["past_milestones"])
                    if s.get("past_milestones") is not None
                    else list(past_milestones)
                )
                if is_critical or float(rng.random()) < cruise_keep_prob:
                    sample_rec = {
                        "shard": shard_name,
                        "ep_key": ep_key,
                        "step_idx": s_idx,
                        "prev_idx": max(0, s_idx - 1),
                        "instruction": ep["instruction"],
                        "past_milestones": step_past_ms,
                        "action_chunk": s["action_chunk"],
                        "think": s.get("think"),
                        "done": bool(s.get("done", False)),
                    }
                    reps = max(1, int(milestone_repeat)) if is_transition else 1
                    for _ in range(reps):
                        self.samples.append(sample_rec)
                if ms and (not past_milestones or past_milestones[-1] != ms):
                    past_milestones.append(ms)

        # Close main-process handles before DataLoader forks/spawns workers
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()

    def __len__(self) -> int:
        return len(self.samples)

    def _read_member(self, shard_name: str, member_name: str) -> bytes:
        fh = self._handles.get(shard_name)
        if fh is None:
            fh = (self.shards_dir / shard_name).open("rb")
            self._handles[shard_name] = fh
        offset, size = self._tar_index[shard_name][member_name]
        fh.seek(offset)
        return fh.read(size)

    def _load_frame(self, shard_name: str, ep_key: str, frame_idx: int) -> Image.Image:
        jpg_bytes = self._read_member(shard_name, f"{ep_key}_t{frame_idx:03d}.jpg")
        with Image.open(io.BytesIO(jpg_bytes)) as im:
            rgb = im.convert("RGB")
            if rgb.size != (self.train_width, self.train_height):
                rgb = rgb.resize((self.train_width, self.train_height), Image.Resampling.BILINEAR)
            return rgb

    def _encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        frames = [
            self._load_frame(s["shard"], s["ep_key"], s["prev_idx"]),
            self._load_frame(s["shard"], s["ep_key"], s["step_idx"]),
        ]
        if self.visual_aug:
            frames = apply_consistent_visual_aug(frames, self._aug_rng)
        vis = self.processor.image_processor(images=frames, return_tensors="pt")
        pixel_values = vis["pixel_values"]
        image_grid_thw = vis["image_grid_thw"]

        merge_sq = int(getattr(self.processor.image_processor, "merge_size", 2)) ** 2
        grid0 = image_grid_thw[0]
        tokens_per_frame = int(int(grid0[0]) * int(grid0[1]) * int(grid0[2])) // merge_sq
        vision_ids = [self.vision_start_id] + [self.image_pad_id] * tokens_per_frame + [self.vision_end_id]

        prompt_ids = build_window_prompt_ids(
            instruction=s["instruction"],
            past_milestones=s["past_milestones"],
            encode_text=self._encode_text,
            vision_placeholder_ids=vision_ids,
        )
        target_ids = build_window_target_ids(
            action_chunk=np.asarray(s["action_chunk"], dtype=np.float64),
            think=s["think"],
            done=s["done"],
            action_tokenizer=self.action_tokenizer,
            encode_text=self._encode_text,
        )

        input_ids_list = prompt_ids + target_ids
        labels_list = [-100] * len(prompt_ids) + target_ids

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
        }
