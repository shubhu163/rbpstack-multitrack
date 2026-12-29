#!/usr/bin/env python3
import argparse
import pandas as pd
from Bio import SeqIO
import matplotlib.pyplot as plt

def parse_header_ids(desc, strip_versions=True):
    parts = desc.split("|")
    if len(parts) < 2:
        return None, None

    tid = parts[0].strip()
    gid = parts[1].strip()

    if strip_versions:
        if "." in tid:
            tid = tid.split(".", 1)[0]
        if "." in gid:
            gid = gid.split(".", 1)[0]

    return tid, gid

def load_tg_maps(fasta_path, strip_versions=True):
    t2g = {}
    genes = set()
    for rec in SeqIO.parse(fasta_path, "fasta"):
        tid, gid = parse_header_ids(rec.description, strip_versions=strip_versions)
        if tid and gid:
            t2g[tid] = gid
            genes.add(gid)
    return t2g, genes

def main(train_fa, test_fa, out_txt, csv_path=None, out_csv=None, strip_versions=True):
    train_t2g, train_genes = load_tg_maps(train_fa, strip_versions=strip_versions)
    test_t2g,  test_genes  = load_tg_maps(test_fa,  strip_versions=strip_versions)

    print(f"[INFO] Train genes: {len(train_genes)}")
    print(f"[INFO] Test genes:  {len(test_genes)}")

    new_genes = test_genes - train_genes
    print(f"[INFO] Test-only genes: {len(new_genes)}")

    test_transcripts_new_gene = [tid for tid, gid in test_t2g.items() if gid in new_genes]
    test_transcripts_new_gene = sorted(test_transcripts_new_gene)
    print(f"[INFO] Test transcripts with new genes: {len(test_transcripts_new_gene)}")

    with open(out_txt, "w") as f:
        for tid in test_transcripts_new_gene:
            f.write(f"{tid}\n")
    print(f"[INFO] Saved transcript list: {out_txt}")

    # -----------------------------------------------------------------------------------------
    # ✅ BOX PLOT SECTION (ADDED)
    # -----------------------------------------------------------------------------------------
    if csv_path:
        df = pd.read_csv(csv_path)
        col = "TranscriptID"

        # normalize versions
        if strip_versions and df[col].dtype == object:
            df[col] = df[col].str.split(".", n=1, expand=True)[0]

        # Map test gene IDs onto CSV transcripts
        df["GeneID"] = df[col].map(test_t2g)
        df["IsNewGene"] = df["GeneID"].isin(new_genes)

        # save filtered CSV if needed
        filtered = df[df[col].isin(set(test_transcripts_new_gene))]
        out_csv = out_csv or "test_new_gene_transcripts.csv"
        filtered.to_csv(out_csv, index=False)
        print(f"[INFO] Filtered CSV rows: {len(filtered)}")
        print(f"[INFO] Saved filtered CSV: {out_csv}")

        # ----------------------- BOX PLOT ---------------------------------
        metrics = ["Pearson", "Spearman", "AUROC", "AUPRC"]

        for metric in metrics:
            if metric not in df.columns:
                continue

            plt.figure(figsize=(6,4))
            df.boxplot(column=metric, by="IsNewGene")
            plt.title(f"{metric} distribution: New-gene vs Existing-gene")
            plt.suptitle("")
            plt.xticks([1,2], ["Existing gene", "New gene"])
            plt.ylabel(metric)
            plt.tight_layout()
            outplot = f"boxplot_{metric}_newgene.png"
            plt.savefig(outplot, dpi=200)
            print(f"[INFO] Saved plot: {outplot}")
    # -----------------------------------------------------------------------------------------


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Find test transcripts whose gene is NOT present in train and plot metrics.")
    ap.add_argument("--train_fa", required=True)
    ap.add_argument("--test_fa", required=True)
    ap.add_argument("--out_txt", default="test_transcripts_with_new_genes.txt")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--keep_versions", action="store_true")
    args = ap.parse_args()

    main(
        train_fa=args.train_fa,
        test_fa=args.test_fa,
        out_txt=args.out_txt,
        csv_path=args.csv,
        out_csv=args.out_csv,
        strip_versions=(not args.keep_versions),
    )
