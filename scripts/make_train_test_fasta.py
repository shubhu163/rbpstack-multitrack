#!/usr/bin/env python3
# subset_fasta_by_id.py
import argparse, csv
from Bio import SeqIO

def load_ids(csv_path, id_col="TranscriptID"):
    ids = []
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        if id_col not in r.fieldnames:
            raise SystemExit(f"[err] column '{id_col}' not found in {csv_path}. Fields: {r.fieldnames}")
        for row in r:
            tid = row[id_col].split("|")[0].strip()  # be tolerant to headers like "ENST...|..."
            if tid:
                ids.append(tid)
    return set(ids)

def subset(fasta_in, ids, fasta_out):
    idset = set(ids)
    n = 0
    with open(fasta_out, "w") as out_f:
        for rec in SeqIO.parse(fasta_in, "fasta"):
            tid = rec.id.split("|")[0]
            if tid in idset:
                SeqIO.write(rec, out_f, "fasta")
                n += 1
    print(f"[ok] wrote {n} records to {fasta_out}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, help="Master transcript FASTA (e.g., gencode.v45.tsl2.transcripts.fasta)")
    ap.add_argument("--train_csv", required=True, help="Train CSV with column TranscriptID")
    ap.add_argument("--test_csv",  required=True, help="Test  CSV with column TranscriptID")
    ap.add_argument("--val_csv",  required=True, help="Test  CSV with column TranscriptID")
    ap.add_argument("--train_out", default="train.fasta")
    ap.add_argument("--val_out", default="val.fasta")
    ap.add_argument("--test_out",  default="test.fasta")
    args = ap.parse_args()

    train_ids = load_ids(args.train_csv, "TranscriptID")
    test_ids  = load_ids(args.test_csv,  "TranscriptID")
    val_ids = load_ids(args.val_csv,  "TranscriptID")

    subset(args.fasta, train_ids, args.train_out)
    subset(args.fasta, test_ids,  args.test_out)
    subset(args.fasta, val_ids,  args.val_out)


if __name__ == "__main__":
    main()
