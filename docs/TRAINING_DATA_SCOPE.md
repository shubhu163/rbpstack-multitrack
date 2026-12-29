# Included Training Data and Evidence

All paths below refer to original saved Hydra config files under
`docs/provenance/hydra_runs/`. The files were read as structured YAML. These
records establish configured data paths; they do not alone prove successful
completion of every saved run.

| Dataset | K562 example config | HepG2 example config |
| --- | --- | --- |
| lncRNA pretraining, seed 42 | `2025-10-12/22-57-27/.hydra/config.yaml` | `2025-10-11/15-00-23/.hydra/config.yaml` |
| lncRNA fine-tuning, seed 42 | `2025-10-21/23-29-33/.hydra/config.yaml` | `2025-10-13/17-04-28/.hydra/config.yaml` |
| mRNA pretraining, seed 42 | `2025-10-18/17-44-09/.hydra/config.yaml` | `2025-10-18/17-38-00/.hydra/config.yaml` |
| mRNA fine-tuning, seed 42 | `2025-10-28/13-01-54/.hydra/config.yaml` | `2025-10-28/15-33-11/.hydra/config.yaml` |

Each complete RaggedMmap dataset is included under `data/memory_maps/`, not
just its index CSVs. Companion offsets, shapes, dtype metadata, RBP vocabulary
files, and train/validation/test indexes are kept together for both cell lines.

The retained two final checkpoints belong to the lncRNA branch. The mRNA
training inputs are preserved because they were used in the related experiments,
but additional mRNA/intermediate checkpoints remain excluded by the explicit
two-checkpoint scope. No control, negative-composition, v2, or MMseqs-0.8 map
variants are included.

The full transcript FASTA, TPM tables, peak tables, original RBP vocabularies,
and available clustering TSVs are present elsewhere under `data/`.

## What Complete Means Here

This bundle contains processed inputs for the included training/evaluation
branches and the two retained final models. It is not a raw-sequencing archive:
BAM/FASTQ/raw count exports and installed environments are not included.
Environment specifications and preprocessing source are included. Exact
reproduction of retired model outputs may require deliberately excluded
checkpoints, as documented in `CHECKPOINT_SELECTION.md`.

The sister multilabel project uses transcript FASTA plus binary label CSVs for
training. Its quantitative maps are auxiliary data for track figures; they are
not the multilabel training labels.
