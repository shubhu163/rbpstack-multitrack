python ../../../scripts/make_train_test_fasta.py --fasta /nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/data/assets/gencode.v45.transcripts.fa \
 --train_csv "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/data/memory_maps/rbp_mmaps_lncrna_finetune_seed=42/HepG2/HepG2_train_index.csv" \
 --test_csv "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/data/memory_maps/rbp_mmaps_lncrna_finetune_seed=42/HepG2/HepG2_test_index.csv" \
 --val_csv "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/data/memory_maps/rbp_mmaps_lncrna_finetune_seed=42/HepG2/HepG2_test_index.csv"



#!/bin/bash
set -euo pipefail

OUTDIR=mmseqs2_train_test_search
TMPDIR=mmseqs2_tt_tmp
THREADS=32
MIN_ID=0.5      # allow 50% identity+
COV_MODE=1
COV_FRAC=0.7  # 80% coverage on query (and we’ll also filter by target cov later)

mkdir -p "$OUTDIR" "$TMPDIR"

echo "[1/4] createdb"
mmseqs createdb test.fasta  "$OUTDIR/testDB"
mmseqs createdb train.fasta "$OUTDIR/trainDB"

echo "[2/4] search"
mmseqs search "$OUTDIR/testDB" "$OUTDIR/trainDB" "$OUTDIR/align" "$TMPDIR" \
 --search-type 3 \
  --min-seq-id $MIN_ID \
  --cov-mode $COV_MODE -c $COV_FRAC \
  --threads $THREADS

echo "[3/4] convertalis"
# include qcov and tcov; pident is percent identity
mmseqs convertalis "$OUTDIR/testDB" "$OUTDIR/trainDB" "$OUTDIR/align" "$OUTDIR/hits.tsv" \
  --format-output "query,target,pident,qcov,tcov,alnlen,evalue,bits"

echo "[done] hits at $OUTDIR/hits.tsv"


 python  ../../../scripts/mmseq_similarity_train_test_v2.py --metrics_csv ../HepG2_rinalmo_full_per_sample_metrics.csv --metric Pearson \
 --hits_tsv mmseqs2_train_test_search/hits.tsv --outdir . --min_qcov 0.5 --min_tcov 0.86

python ../../../scripts/test_histogram_ideal_test.py ideal_test_similarity_v2.csv