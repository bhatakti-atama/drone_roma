"""Download Drone ROMA WebDataset shards from Hugging Face Hub (zero-unpack)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Drone ROMA dataset from HF Hub.")
    parser.add_argument("--repo-id", type=str, default="bhataktiAtama/drone-roma-v1")
    parser.add_argument("--out-dir", type=str, default="data_v1")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading hf://datasets/{args.repo_id} -> {out_dir} ...")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out_dir),
        token=token,
    )
    print("Download complete (zero-unpack byte-offset tar indexing enabled).")


if __name__ == "__main__":
    main()
