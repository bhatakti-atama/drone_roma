"""RunPod Balance & Budget Gate (Gate 0).

Queries the live RunPod account balance via GraphQL and enforces:
  live_balance >= estimated_cost * safety_multiplier (default 1.5x).

Exits 0 if sufficient, exits 1 with a clear alert if insufficient.
Never prints RUNPOD_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path


def _load_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    for candidate in (Path(".env.runpod"), Path.home() / ".env.runpod"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("RUNPOD_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ERROR: RUNPOD_API_KEY not found in environment or .env.runpod")


def fetch_runpod_balance(api_key: str) -> float:
    url = "https://api.runpod.io/graphql"
    payload = json.dumps({"query": "{ myself { clientBalance } }"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "drone-roma-budget-gate/0.1",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    balance = data.get("data", {}).get("myself", {}).get("clientBalance")
    if balance is None:
        raise RuntimeError(f"Unexpected RunPod response shape: {data}")
    return float(balance)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 0: Check RunPod balance before provisioning.")
    parser.add_argument("--estimated-usd", type=float, required=True, help="Estimated run cost in USD")
    parser.add_argument("--safety-mult", type=float, default=1.5, help="Required balance multiplier")
    parser.add_argument("--label", type=str, default="RunPod burst", help="Human-readable task label")
    args = parser.parse_args()

    api_key = _load_api_key()
    balance = fetch_runpod_balance(api_key)
    required = args.estimated_usd * args.safety_mult

    print(
        f"[Gate 0 | {args.label}] Live RunPod balance: ${balance:.2f} | "
        f"Estimated cost: ${args.estimated_usd:.2f} | "
        f"Required ({args.safety_mult:.1f}x buffer): ${required:.2f}"
    )
    if balance < required:
        print(
            f"GATE 0 BLOCKED: Insufficient RunPod balance (${balance:.2f} < ${required:.2f}) "
            f"for '{args.label}'. Please top up RunPod before provisioning.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"GATE 0 PASSED: Sufficient balance for '{args.label}'.")


if __name__ == "__main__":
    main()
