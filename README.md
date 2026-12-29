# RBPStack Multitrack

Standalone code and local data bundle for per-nucleotide RBP-binding track
prediction. This is separate from the transcript-level multilabel classifier.
The RiNALMo/ByteNet/Transformer predictor returns nonnegative tracks for 138
K562 RBPs or 104 HepG2 RBPs. Training selects the target channel for each
transcript-RBP example; it does not treat these targets as binary labels.

## Layout

- `bin/`: model, track dataset/collator, regression losses, Lightning module.
- `configs/`: separate portable K562 and HepG2 configs and a shared base.
- `docs/provenance/`: locally preserved original Hydra run configs.
- `configs/resolved/`: generated, fully resolved configs for historical scripts.
- `scripts/`: training/testing wrappers and original evaluation/plotting scripts.
- `scripts/setup/`: snapshot download, path preparation, collection, validation, inventory.
- `data/assets/`: Gencode v45 FASTA, TPM tables, and eCLIP peak tables.
- `data/memory_maps/`: the four used mRNA/lncRNA pretraining/fine-tuning datasets for both cell lines, with split indexes.
- `data/vocabs/`: the original model RBP vocabularies, preserved independently.
- `data/clustering/`: available 80% and 90% identity clustering TSVs.
- `models/rinalmo-giga/`: pinned pretrained model and tokenizer, local only.
- `model_weights/`: only the two primary fine-tuned checkpoints, local only.
- `baselines/reformer/`: Reformer source, prepared HDF5 inputs, models, and comparison outputs.
- `results/`: saved figures/tables/caches with separate source and legacy output trees.
- `reproduction/`: preserved related preprocessing and older model source.
- `docs/`: dependency audit, local file inventory, and validation report.

## Environment and snapshot

Run commands from this directory. Create the analysis/training environment:

```bash
conda env create -f environment.yml
conda activate rbpllm
python scripts/setup/prepare_paths.py
```

The local bundle already contains the backbone. For a code-only checkout:

```bash
python scripts/setup/download_rinalmo_snapshot.py
```

The downloader pins `multimolecule/rinalmo-giga` revision
`8df4cd32d1527aa4556dca121f17ad9df8256084`, not the latest revision.
Set `RBPTRACK_RINALMO_SNAPSHOT` to use another local location for that snapshot.
Reformer includes its upstream dependency instructions in its own README;
baseline retraining has not been validated in the modern multitrack environment.

## Verify Local Inputs

```bash
python scripts/setup/verify_bundle.py
python scripts/setup/verify_bundle.py --trust-checkpoints
```

The first checks RaggedMmap/index consistency and example track values. The
second also loads the two primary, trusted local checkpoints with strict
state-dictionary matching and runs real short examples through the predictor.
Only use the trust option for checkpoints from a source you trust: historical
Lightning checkpoint files contain serialized Python objects.

## Train and Test

```bash
bash scripts/train_k562.sh
bash scripts/train_hepg2.sh
```

W&B is disabled by default; CSV logging does not need remote credentials.
The default dataset is `rbp_mmaps_lncrna_finetune_seed=42`. These are portable
starting configurations, not a claim that all historical runs used identical
optimizer settings. Saved original configs are under `docs/provenance/`.

The four original seed-42 mRNA/lncRNA training datasets are bundled.
Alternate-split and control maps are deliberately excluded. Only the two
primary final lncRNA model checkpoints are included, as requested.

To test the checkpoint referenced by the primary K562 comparison scripts:

```bash
export RBPTRACK_CONFIG=k562
export RBPTRACK_CHECKPOINT="$PWD/model_weights/hf-rinalmo-hybrid-K562-4500-ft-newdata-run-2-3-0.5549.ckpt"
export RBPTRACK_TRUST_CHECKPOINT=1
bash scripts/test_checkpoint.sh
```

For HepG2, use `RBPTRACK_CONFIG=hepg2` with
`hf-rinalmo-hybrid-HepG2-4500-ft-3-newdata-36-0.5183.ckpt`.
Passing a checkpoint to training loads model weights as a warm start; it does
not resume the optimizer/scheduler state. GPU training is recommended. A short
CPU test can override `trainer.accelerator=cpu trainer.precision=32-true`.

## Transfer and Scope

After relocating the bundle, rerun `python scripts/setup/prepare_paths.py`.
For old argparse evaluation scripts use `configs/resolved/k562.yaml` or
`configs/resolved/hepg2.yaml`, not the Hydra composition files directly, and
set `PYTHONPATH` to the repository root.

Read `docs/BUNDLE_GUIDE.md` for data provenance, known missing historical
references, archive size, and verification limits. Data, model payloads, baseline
assets, and output caches are kept out of normal Git history. A code-only clone
does not include the offline data bundle. Raw BAM/FASTQ/count exports and
installed conda environments are not included.
