"""Upload generated Drone ROMA WebDataset folder to a private Hugging Face dataset repo."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Push Drone ROMA dataset to Hugging Face Hub.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. username/drone-roma-v1")
    parser.add_argument("--public", action="store_true", help="Create public repo (default: private)")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required.")

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=not args.public,
        exist_ok=True,
    )
    print(f"Uploading {data_dir} -> hf://datasets/{args.repo_id} (private={not args.public})...")
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(data_dir),
        commit_message="Upload Drone ROMA v1 (5,000 validated MuJoCo episodes)",
    )
    print(f"Upload complete: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
