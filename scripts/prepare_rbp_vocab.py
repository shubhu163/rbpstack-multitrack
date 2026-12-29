#!/usr/bin/env python3
# build_rbp_vocab_simple.py
# Usage: python build_rbp_vocab_simple.py input.csv [output.txt]

import sys, csv,os

def main():
    if len(sys.argv) < 3:
        print("Usage: python build_rbp_vocab_simple.py input.csv cell_line outdir")
        return
    in_csv = sys.argv[1]
    txt = f"{sys.argv[2]}_rbp_vocab.txt"
    out_txt = os.path.join(sys.argv[3],txt)

    uniq = []
    seen = set()

    with open(in_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "RBP Name" not in reader.fieldnames:
            raise ValueError(f"'RBP Name' column not found. Columns: {reader.fieldnames}")
        for row in reader:
            raw = row["RBP Name"].strip()
            # If the field ever contains comma-separated names, keep it simple:
            for name in [p.strip() for p in raw.split(",") if p.strip()]:
                if name not in seen:
                    seen.add(name)
                    uniq.append(name)

    with open(out_txt, "w", encoding="utf-8") as f:
        for name in uniq:
            f.write(name + "\n")

    print(f"[ok] wrote {len(uniq)} RBPs to {out_txt}")

if __name__ == "__main__":
    main()
