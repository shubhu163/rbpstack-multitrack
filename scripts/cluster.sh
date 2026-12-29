#!/usr/bin/env bash
set -euo pipefail
# FASTA, new output directory, optional threads
mkdir "${2:?provide new directory}"
mmseqs createdb "$1" "$2/rna"
mmseqs cluster "$2/rna" "$2/groups" "$2/tmp" --min-seq-id 0.9 -c 0.9 --cov-mode 0 --threads "${3:-4}"
mmseqs createtsv "$2/rna" "$2/rna" "$2/groups" "$2/clusters.tsv"
