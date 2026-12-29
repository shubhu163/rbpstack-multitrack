#!/usr/bin/env python3
"""Rebase historical inputs and export fully resolved per-cell configs."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def main():
    state = ROOT / "docs/path_state.json"
    previous = json.loads(state.read_text())["root"] if state.exists() else str(ROOT)
    original = "/nfs/hpc/share/joshishu/rbp_binding"
    mappings = {
        original + "/rbp_project/multitrack/reformer_baseline": str(ROOT / "baselines/reformer"),
        original + "/rbp_project/multitrack/results": str(ROOT / "results/source_results"),
        original + "/rbp_project/multitrack": str(ROOT),
        original + "/rbpllm/task_3/pretraining_checkpoints": str(ROOT / "model_weights"),
        original + "/rbpllm/task_3/checkpoints": str(ROOT / "model_weights"),
        original + "/rbpllm/task_3/results": str(ROOT / "results/legacy_task3"),
        original + "/pipeline/rbp_memory_maps": str(ROOT / "data/memory_maps"),
        original + "/pipeline/assets": str(ROOT / "data/assets"),
        original: str(ROOT / "reproduction/rbp_binding"),
        "/nfs/hpc/share/joshishu/huggingface/models--multimolecule--rinalmo-giga/snapshots/8df4cd32d1527aa4556dca121f17ad9df8256084": str(ROOT / "models/rinalmo-giga"),
        "/nfs/hpc/share/joshishu/huggingface": str(ROOT / "models/huggingface"),
        previous: str(ROOT),
        str(ROOT): str(ROOT),
    }
    pattern = re.compile("|".join(re.escape(p) for p in sorted(mappings, key=len, reverse=True)))
    count = 0
    for directory in ["scripts", "baselines", "reproduction", "results/source_results", "results/legacy_task3"]:
        for path in (ROOT / directory).rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".sh", ".yaml", ".yml", ".json", ".csv", ".md", ".txt", ".nf", ".config"}:
                continue
            if path == Path(__file__).resolve() or path.stat().st_size > 32 * 1024 * 1024:
                continue
            try:
                before = path.read_text()
            except UnicodeError:
                continue
            after = pattern.sub(lambda m: mappings[m.group()], before)
            if after != before:
                path.write_text(after)
                count += 1
    state.write_text(json.dumps({"root": str(ROOT)}, indent=2) + "\n")
    # Historical argparse scripts use OmegaConf.load, not Hydra composition.
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    export = ROOT / "configs/resolved"
    export.mkdir(exist_ok=True)
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        for cell in ["k562", "hepg2"]:
            cfg = compose(config_name=cell)
            for group, keys in {"data": ["fasta_file", "mmap_file", "tpm_file", "rbp_vocab_path", "model_id", "cache_dir"], "model": ["peaks_file"]}.items():
                for key in keys:
                    p = Path(str(cfg[group][key]))
                    if not p.is_absolute():
                        cfg[group][key] = str(ROOT / p)
            OmegaConf.save(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), export / f"{cell}.yaml")
    print(f"Rebased {count} historical files and exported configs/resolved/{{k562,hepg2}}.yaml")


if __name__ == "__main__":
    main()
