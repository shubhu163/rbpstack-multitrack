# RBP binding tracks from eCLIP BAMs

Build peak-filtered and all-transcript control-corrected RaggedMmaps. The runner uses the original
positive-only builder. It creates a new output directory and never renames source BAMs.

## Install and test

Use Python 3.11 in a virtual environment on Linux with symlink support.

```sh
python -m pip install -r requirements.txt
python smoke.py
```

The test generates three small BAMs, checks minus-strand exon order and reads
back a known corrected track. It supplies precomputed peaks and clusters.

## Prepare inputs

Copy example.tsv to samples.tsv. Use one row per RBP with two coordinate-sorted
genomic IP BAMs and the matching control BAM. Paths are relative to the manifest
or absolute. Assign accessions using experiment metadata. The runner cannot infer
control identity or library orientation. Verify the same-strand counting convention
for your library. Coordinate-sort unsorted downloads with samtools sort first.

Use matching GRCh38 contigs and versioned transcript IDs across these inputs.
The historical project used GENCODE v45. From the original workspace the files
are under rbp_binding/pipeline/assets and peaks.

* Gzipped primary assembly GTF and plain transcript FASTA with transcript ID
  before the first pipe. Transcript type filtering uses FASTA header text.
* Two-column MMseqs representative/member TSV without a header. Prefer the
  archived mmseqs_RNA_clusters_90_pct_id.tsv for comparisons. To make a new
  file with MMseqs2 installed, run
  `bash scripts/cluster.sh transcripts.fa groups 4` and use groups/clusters.tsv.
  This chooses 90% identity and bidirectional 90% coverage. The archived
  launchers disagree on parameters, so exact regeneration is unverified.
* Transcript peak table such as HepG2_peaks_list_ENCORE.txt. To build it,
  put one path per line in HepG2_peaks_list.txt pointing to uncompressed
  ten-column peak BEDs named HepG2_AGGF1_etc.bed (second field is the RBP).
  Run `python scripts/map_peaks.py HepG2_peaks_list.txt annotation.gtf` with
  an uncompressed GTF in a fresh directory. This writes the table in the
  current directory. Use published peaks or supply independently called peaks.
  Peak calling from BAMs is outside this workflow.

## Run

```sh
python scripts/prepare.py --manifest samples.tsv --cell HepG2 \
  --gtf annotation.gtf.gz --fasta transcripts.fa \
  --clusters groups/clusters.tsv --peaks HepG2_peaks_list_ENCORE.txt \
  --mode both --out runs/hepg2
```

Choose which mmaps to write with --mode.

| Mode | Selection | Output relative to --out |
| --- | --- | --- |
| both | Compute coverage once and build both datasets | peaks/HepG2 and all/HepG2 |
| peaks (default) | Require a peak for each transcript and RBP | HepG2 |
| all | Ignore peak annotations entirely. Omit --peaks | HepG2 |

Both modes retain the same read threshold, length cap, positive signal filter
and control correction. Each mmap has its own index files and independent
cluster split. The all_index.csv in each directory indexes that dataset only.

Add --check for file and BAM header checks only. Add --ttype lncrna or
--ttype mrna to restrict transcript types. Use a fresh directory for each run.
The serial runner is intended for a compute node. It stages BAM symlinks and
indexes under tracks/, then writes coverage TSVs for the selected candidates.
Keep source BAMs available for the links. A failed run can leave partial output.

The original IP threshold is 100 distinct read names per transcript before
strand filtering (--min-ip). Controls use zero. The old pipeline reversed
minus-strand exon order and then reversed the whole vector. The new default
reverses once. Use --legacy-minus to reproduce the old coverage convention.
The peak mapper sorts exons and keeps overlaps at coordinate zero.

The builder combines replicate RPMs by mapped depth, subtracts control RPM
and multiplies the difference D by sigmoid(5 × (D − 0.85)), clipping below
zero. Missing or zero control rows become zero background. Review the printed
counters. Only positive sums and transcripts at most 5000 bases are retained.
The output cell directory contains (length, 1) float32 tracks and all/train/val/test
index CSVs. Position is the zero-based mmap index. Splits are by filtered
clusters with seed 42 and approximate proportions 70/20/10. Independent runs
can share transcripts across splits. Check overlap before combining datasets.

## Additional scripts

* scripts/rbp_track.py contains the shared coverage logic from the original
  IP and control counters. The scheduler-specific launchers are omitted.
* scripts/rbp_mmaps_mmseq_control.py is the main builder. The runner explicitly
  selects sigmoid. Calling the builder directly defaults to logratio.
* scripts/rbp_mmaps_mmseq_control_v2.py is an alternative for sampling negatives.
* scripts/fit_global_sigmoid_params.py is an optional calibration utility.
  Its output is not automatically applied. Use --help for standalone options.

Only code and the example manifest belong in Git. Keep real manifests,
reference files, BAMs, results and logs outside the repository.
