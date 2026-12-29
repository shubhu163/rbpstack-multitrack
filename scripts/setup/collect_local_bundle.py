#!/usr/bin/env python3
"""Audit and collect local multitrack dependencies without changing originals."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
SKIP = {".git", "__pycache__", ".cache", ".mypy_cache", "wandb", "wandb_logs", "lightning_logs", "outputs"}
TEXT = {".py", ".sh", ".yaml", ".yml", ".md", ".txt", ".json", ".csv", ".tsv", ".nf", ".config", ".ipynb"}


def files(directory):
    for base, dirs, names in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in SKIP and "_tmp" not in d]
        for name in names:
            path = Path(base) / name
            if path.is_file():
                yield path


def copy_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    # Text is independent; immutable large tensors/maps can share disk blocks.
    if source.suffix not in TEXT and source.stat().st_size > 1024 * 1024:
        os.link(source.resolve(), target)
    else:
        shutil.copy2(source, target, follow_symlinks=True)


def copy_tree(source, target):
    for path in files(source):
        if path.suffix in {".out", ".log", ".pyc"} or path.name.startswith("deleteme"):
            continue
        copy_file(path, target / path.relative_to(source))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--all-historical-datasets", action="store_true", help="Opt in to otherwise excluded historical/control maps")
    ap.add_argument("--all-historical-checkpoints", action="store_true", help="Opt in to otherwise excluded historical weights")
    args = ap.parse_args()
    source = args.source_root.resolve()
    project = source / "rbp_project/multitrack"
    legacy = source / "rbpllm/task_3"
    texts = []
    for directory in [project, legacy / "configs", legacy / "scripts"]:
        for path in files(directory):
            if path.suffix in {".py", ".sh", ".yaml", ".yml", ".md"}:
                texts.append(path.read_text(errors="replace"))
    text = "\n".join(texts)
    checkpoint_names = sorted(set(re.findall(r"[A-Za-z0-9][A-Za-z0-9_.=+-]*\.ckpt", text)))
    available = {}
    for directory in [legacy / "checkpoints", legacy / "pretraining_checkpoints", source / "rbpstack/checkpoints"]:
        for path in directory.glob("*.ckpt"):
            available.setdefault(path.name, path)
    selected = {name: available[name] for name in checkpoint_names if name in available}
    # Keep pretraining starting points, not every intermediate fine-tuning epoch.
    for path in (legacy / "pretraining_checkpoints").glob("*.ckpt"):
        selected.setdefault(path.name, path)
    historical_checkpoints = sorted(selected)
    primary = {
        "hf-rinalmo-hybrid-K562-4500-ft-newdata-run-2-3-0.5549.ckpt",
        "hf-rinalmo-hybrid-HepG2-4500-ft-3-newdata-36-0.5183.ckpt",
    }
    if not args.all_historical_checkpoints:
        selected = {name: path for name, path in selected.items() if name in primary}
    maps_root = source / "pipeline/rbp_memory_maps"
    map_names = sorted(set(re.findall(r"rbp_mmaps_[A-Za-z0-9_.=+-]+", text)))
    used_datasets = {
        "rbp_mmaps_mrna_pretrain_seed=42", "rbp_mmaps_mrna_finetune_seed=42",
        "rbp_mmaps_lncrna_pretrain_seed=42", "rbp_mmaps_lncrna_finetune_seed=42",
    }
    maps = [maps_root / name for name in map_names if (maps_root / name).is_dir()
            and (args.all_historical_datasets or name in used_datasets)]
    report = {"source_root": str(source), "selected_checkpoint_sources": {k: str(v) for k,v in selected.items()},
              "checkpoint_bytes": sum(p.stat().st_size for p in selected.values()),
              "historical_checkpoint_references_not_bundled": [n for n in historical_checkpoints if n not in selected],
              "unavailable_checkpoint_references": [n for n in checkpoint_names if n.startswith("hf-") and n not in available],
              "placeholder_checkpoint_references": [n for n in checkpoint_names if not n.startswith("hf-") and n not in available],
              "selected_mmap_directories": [p.name for p in maps],
              "historical_mmap_references_not_bundled": [n for n in map_names if (maps_root / n).is_dir() and n not in {p.name for p in maps}],
              "unavailable_mmap_references": [n for n in map_names if not (maps_root / n).is_dir()]}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/source_dependency_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "selected_checkpoint_sources"}, indent=2), flush=True)
    if not args.collect:
        return
    for name in ["bin", "scripts", "configs"]:
        copy_tree(project / name, ROOT / name)
    copy_file(project / "train.py", ROOT / "train.py")
    copy_tree(project / "results", ROOT / "results/source_results")
    copy_tree(project / "reformer_baseline", ROOT / "baselines/reformer")
    for directory in [project, legacy / "bin", legacy / "configs", legacy / "scripts", source / "rbpstack", source / "rbpstack_og", source / "pipeline/scripts", source / "pipeline/nextflow_files"]:
        if not directory.exists():
            continue
        for path in files(directory):
            if path.suffix in {".py", ".sh", ".yaml", ".yml", ".md", ".nf", ".config"}:
                copy_file(path, ROOT / "reproduction/rbp_binding" / path.relative_to(source))
    for path in maps:
        # Intermediate rbp_mmaps_* staging folders are not needed for RaggedMmap.
        for child in path.iterdir():
            if child.name in {"HepG2", "K562"} and child.is_dir():
                copy_tree(child, ROOT / "data/memory_maps" / path.name / child.name)
            elif child.is_file() and child.suffix in {".txt", ".sh", ".json", ".csv"}:
                copy_file(child, ROOT / "data/memory_maps" / path.name / child.name)
    for filename in ["gencode.v45.transcripts.fa", "K562_avg_tpm.tsv", "HepG2_avg_tpm.tsv", "K562_peaks_list_ENCORE.txt", "HepG2_peaks_list_ENCORE.txt"]:
        copy_file(source / "pipeline/assets" / filename, ROOT / "data/assets" / filename)
    for cell in ["K562", "HepG2"]:
        vocab = maps_root / "rbp_mmaps_lncrna_pretrain_seed=42" / cell / f"{cell}_rbp_vocab.txt"
        copy_file(vocab, ROOT / "data/vocabs" / vocab.name)
    for name, path in selected.items():
        copy_file(path, ROOT / "model_weights" / name)
    snapshot = source.parent / "huggingface/models--multimolecule--rinalmo-giga/snapshots/8df4cd32d1527aa4556dca121f17ad9df8256084"
    copy_tree(snapshot, ROOT / "models/rinalmo-giga")
    print("Collection finished; originals unchanged.", flush=True)


if __name__ == "__main__":
    main()
