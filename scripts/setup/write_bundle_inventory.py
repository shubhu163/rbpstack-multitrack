#!/usr/bin/env python3
"""Inventory local files without reading large model/track payloads."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    rows, outside_links, secrets, inodes = [], [], [], set()
    logical = unique = 0
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts or "__pycache__" in relative.parts:
            continue
        if path.name in {"bundle_inventory.csv", "bundle_inventory_summary.json"}:
            continue
        if path.is_symlink() and not path.resolve().is_relative_to(ROOT):
            outside_links.append(str(relative))
        if not path.is_file():
            continue
        if path.name in {"git_token.txt", "github_token.txt", "hugging_face_token.txt"}:
            secrets.append(str(relative))
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        logical += stat.st_size
        if inode not in inodes:
            unique += stat.st_size
            inodes.add(inode)
        rows.append({"path": str(relative), "bytes": stat.st_size})
    with (ROOT / "docs/bundle_inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"files": len(rows), "logical_bytes": logical,
               "unique_inode_bytes": unique, "external_symlinks": outside_links,
               "credential_files": secrets}
    (ROOT / "docs/bundle_inventory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if secrets or outside_links:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
