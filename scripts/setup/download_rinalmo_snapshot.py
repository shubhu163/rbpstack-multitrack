#!/usr/bin/env python3
"""Download the exact RiNALMo snapshot used for the paper."""
import argparse
import os
from pathlib import Path

REPO_ID = "multimolecule/rinalmo-giga"
REVISION = "8df4cd32d1527aa4556dca121f17ad9df8256084"


def main():
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--out", default=str(root / "models/rinalmo-giga"))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=REPO_ID, revision=REVISION, local_dir=str(out))
    print(f"RiNALMo snapshot ready: {path}")
    print(f"Revision: {REVISION}")


if __name__ == "__main__":
    main()
