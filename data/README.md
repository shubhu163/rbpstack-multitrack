# Multitrack Processed Training Data

This directory contains the four original seed-42 mRNA/lncRNA training-data
branches used in the saved experiments, each with K562 and HepG2 maps:

- `memory_maps/rbp_mmaps_mrna_pretrain_seed=42/`
- `memory_maps/rbp_mmaps_mrna_finetune_seed=42/`
- `memory_maps/rbp_mmaps_lncrna_pretrain_seed=42/`
- `memory_maps/rbp_mmaps_lncrna_finetune_seed=42/`

Map payloads and companion shape/offset/dtype metadata are included, not only
index files. Keep each dataset directory intact. Split-index CSVs and available
vocab files are included. `vocabs/` holds the explicit ordering used by the
retained model heads. `assets/` holds FASTA, TPM and peak inputs; `clustering/`
holds the available clustering tables.

Controls, v2 and alternative MMseqs-0.8 map variants are excluded. Only the two
requested final lncRNA model checkpoints are in `../model_weights/`; mRNA
training inputs are included but mRNA model weights remain excluded.

Download the WHOLE repository directory, not only this data folder: model
weights, the pinned backbone, configs, environments and source live alongside
it. Raw BAM/FASTQ/count exports are not included. See `../docs/BUNDLE_GUIDE.md`
and `../docs/TRAINING_DATA_SCOPE.md` for scope and provenance.
