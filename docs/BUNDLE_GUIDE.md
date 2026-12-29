# Multitrack Bundle Guide

## What Was Audited

The source project is `rbp_project/multitrack`, including its model/data code,
evaluation and plotting scripts, result-specific command files, and Reformer
baseline. Related sources in `rbpllm/task_3`, `rbpstack`, `rbpstack_og`, and the
pipeline preprocessing scripts were also inspected/collected. Historical Hydra
configs from `rbpllm/task_3/outputs` are preserved separately for provenance.
No files in those original projects were modified or removed.

`source_dependency_audit.json` records every available selected checkpoint,
the selected dataset variants, missing historical references, and placeholder
filenames found in source text. Selection includes references in comments, so
it preserves alternatives without claiming all of them generated final figures.
Only the two primary checkpoint/model pairs are forward-tested.

## Data Layout

`data/assets/` includes the transcript FASTA, both cell-line TPM tables, and
both eCLIP-derived transcript peak tables. Each cell-line memory-map directory
contains `data.ninja` and its companion metadata/offset arrays, split-index
CSVs, and available vocab files. Preserve these directories as units.

The latest bundle includes the four datasets confirmed by saved training configs:

- `rbp_mmaps_mrna_pretrain_seed=42`
- `rbp_mmaps_mrna_finetune_seed=42`
- `rbp_mmaps_lncrna_pretrain_seed=42`
- `rbp_mmaps_lncrna_finetune_seed=42`

Each has K562 and HepG2 train/validation/test indexes. Alternate split and
control variants remain excluded. See `TRAINING_DATA_SCOPE.md` for exact
saved-config evidence. The final retained checkpoints follow the lncRNA
training chain; the mRNA experiment is a separate branch, not an inferred
pretraining stage of those checkpoints. The default portable configs point
to the primary lncRNA fine-tuning maps. RBP vocabulary
ordering is loaded explicitly; it must not be reconstructed arbitrarily when
using a trained multi-output head. The original pretraining vocabulary files
are preserved in `data/vocabs/`; their original mRNA/lncRNA versions were
compared and have identical order for each cell line.

The original model represents each sample as a transcript-RBP pair plus a
quantitative nucleotide track. Index columns include `TranscriptID`, `Position`,
`RBP Name`, `Sum`, and, where supplied, `Label`. Position indexes the RaggedMmap
record; it is not a nucleotide coordinate. `num_tracks=1` is the selected target
track per sample, while `num_rbps=138/104` is the prediction-head width.

## Data Generation Provenance

`scripts/prepare_memory_maps.py` and the preserved pipeline scripts describe
signal/control normalization and dataset construction. The generator supports
multiple target transforms, including log-ratio, nonnegative difference,
sigmoid-weighted difference, and raw signal. Saved dataset-directory shell
commands for seed-42 maps request `--ideal_method sigmoid`; do not describe
these maps as log-ratio merely because the newer generator defaults to that.

Some creation commands refer to an older `/nfs6/...` filesystem and an older
generator path. They are provenance, not portable, validated rebuild commands.
Available clustering TSVs are in `data/clustering/`. Regenerating quantitative
tracks from raw reads additionally requires experiment-specific replicate and
control counts, BAM files/read totals, and any expression filters. Those raw
inputs are not bundled; the completed quantitative maps are.

## Models and Results

The pinned RiNALMo snapshot is fully local. Only the two primary fine-tuned
checkpoints listed below remain in `model_weights/`, using their original
names. The other 17 historical checkpoint copies were removed from this bundle
at the user's request. Originals remain in the source project. Missing,
malformed, and deliberately excluded references are recorded in the audit.

The primary validation checkpoints are:

- K562: `hf-rinalmo-hybrid-K562-4500-ft-newdata-run-2-3-0.5549.ckpt`
- HepG2: `hf-rinalmo-hybrid-HepG2-4500-ft-3-newdata-36-0.5183.ckpt`

These names are taken from existing comparison/evaluation commands, not newly
selected by comparing test scores. Historical checkpoints do not contain a
complete saved model config; portable configs must match their architecture.

See `CHECKPOINT_SELECTION.md` for script-by-script evidence and the important
exception: HepG2 gradient, per-RBP evaluation and Reformer comparison commands
use the different `ft-newdata-run-3-40-0.5136.ckpt` checkpoint. Those analyses
cannot be claimed as exactly reproducible from the two-checkpoint bundle.

`results/source_results/` preserves the multitrack result tree. It contains
older comparison/control analyses as well as current fine-tuning results;
including an output does not endorse it as a final manuscript panel.
`results/legacy_task3/` preserves additional task-3 outputs. Reformer prepared
inputs, official model assets, trained runs and fair-window comparisons remain
together under `baselines/reformer/`. MMseqs scratch folders, broken scratch
symlinks, Python caches, Slurm logs, and Git credential/history directories were
not intentionally included.

## Portability and Validation

Root configs use local paths and environment overrides. The path-preparation
script rewrites known original project locations in copied historical files
and exports resolved configs for argparse scripts. It preserves source configs
under `docs/provenance/` unchanged. Repeat path preparation after relocation.
Conda activation paths, Slurm queues, raw-read paths and hardware choices remain
local settings. A literal old path in provenance is not a bundled input.

The validation report distinguishes dataset metadata checks from actual model
execution. Short sample tests do not validate full-length GPU memory use,
retraining, all historical plots, Reformer retraining, or reproduction of the
reported full-test metrics. Those require separate runs.

Large immutable arrays and checkpoint files may be hard-linked to existing
local payloads. They are not external symlinks; deleting an old directory entry
will not break the bundle. Do not modify a shared weight/map file in place.
Text configs and scripts are independent copies. A ZIP may duplicate hard-linked
payloads, so use the logical byte total in the inventory summary when planning
the download. No remote repository is configured and no ZIP is created yet.
