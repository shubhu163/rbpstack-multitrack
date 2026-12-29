#!/usr/bin/env python3
"""Check multitrack maps and optionally run trusted checkpoints on real samples."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PRIMARY = {
    "K562": "hf-rinalmo-hybrid-K562-4500-ft-newdata-run-2-3-0.5549.ckpt",
    "HepG2": "hf-rinalmo-hybrid-HepG2-4500-ft-3-newdata-36-0.5183.ckpt",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trust-checkpoints", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rbpstack-multitrack-mpl"))
    import numpy as np
    import pandas as pd
    from mmap_ninja import RaggedMmap
    report = {"datasets": {}, "primary_models": {}, "errors": [],
              "checkpoint_testing_requested": args.trust_checkpoints}
    for variant in sorted((ROOT / "data/memory_maps").iterdir()):
        for cell in ["K562", "HepG2"]:
            directory = variant / cell
            if not directory.is_dir():
                continue
            try:
                maps = RaggedMmap(str(directory), mode="r")
                row = {"tracks": len(maps), "splits": {}}
                for split in ["train", "val", "test"]:
                    index = directory / f"{cell}_{split}_index.csv"
                    if not index.exists():
                        row["splits"][split] = "not supplied"
                        continue
                    frame = pd.read_csv(index)
                    positions = pd.to_numeric(frame["Position"], errors="raise")
                    assert ((positions >= 0) & (positions < len(maps))).all(), "out-of-bounds track position"
                    row["splits"][split] = len(frame)
                    if len(frame):
                        track = np.asarray(maps[int(positions.iloc[0])])
                        assert np.isfinite(track).all(), "nonfinite sample track"
                report["datasets"][f"{variant.name}/{cell}"] = row
                print(f"MAP_OK {variant.name}/{cell}", flush=True)
            except Exception as exc:
                report["errors"].append({"dataset": f"{variant.name}/{cell}", "error": str(exc)})
    if args.trust_checkpoints:
        os.environ["RBPTRACK_TRUST_CHECKPOINT"] = "1"
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        from hydra import compose, initialize_config_dir
        from bin.checkpoints import load_trusted_state
        from bin.data import RBPDataModule, RBPDataset, dynamic_collate_fn
        from bin.module import RBPTrainingModule
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            for cell, filename in PRIMARY.items():
                cfg = compose(config_name=cell.lower())
                dm = RBPDataModule(cfg.data)
                assert len(dm.rbp2idx) == cfg.model.num_rbps
                frame = pd.read_csv(Path(cfg.data.mmap_file) / f"{cell}_test_index.csv")
                assert set(frame["RBP Name"]).issubset(dm.rbp2idx)
                with tempfile.TemporaryDirectory(prefix="rbptrack-verify-") as temporary:
                    index = Path(temporary) / "sample.csv"
                    frame.head(1).to_csv(index, index=False)
                    sample = RBPDataset(cfg.data.fasta_file, dm.rbp2idx, None,
                                        cfg.data.mmap_file, str(index), dm.tk,
                                        tpm_file=cfg.data.tpm_file, max_len=64,
                                        tpm_dim=cfg.data.tpm_dim, use_tpm=cfg.data.use_tpm)
                    batch = dynamic_collate_fn([sample[0]], pad_idx=dm.pad_idx,
                                               max_seq_len=64, num_tracks=1)
                    assert batch is not None, "sample was filtered by collator"
                    tokens, mask, targets, tpm, rbps, tids, indices = batch
                    module = load_trusted_state(RBPTrainingModule(cfg.model), ROOT / "model_weights" / filename).eval()
                    with torch.no_grad():
                        predictions, out_mask = module(tokens, mask, tpm)
                    assert predictions.shape[-1] == cfg.model.num_rbps
                    assert predictions.shape[:2] == out_mask.shape
                    assert torch.isfinite(predictions).all() and (predictions >= 0).all()
                    report["primary_models"][cell] = {"checkpoint": filename,
                        "num_rbps": cfg.model.num_rbps, "strict_load": "passed",
                        "real_sample_forward": "passed", "prediction_shape": list(predictions.shape),
                        "target_shape": list(targets.shape), "transcript_id": tids[0]}
                    print(f"MODEL_OK {cell} {tuple(predictions.shape)}", flush=True)
                    del module, sample, dm
                    gc.collect()
    (ROOT / "docs/bundle_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
