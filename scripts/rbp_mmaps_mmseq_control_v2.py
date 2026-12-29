#!/usr/bin/env python3
import os, csv, gzip, random, argparse, pysam, sys
import numpy as np
from scipy.special import expit
import pandas as pd
from Bio import SeqIO
from mmap_ninja import RaggedMmap
from typing import Dict, Iterable, Tuple, Set, Optional

# ---------------------------- Tunables ---------------------------- #
SEQ_LEN_CAP = 5000  # drop transcripts longer than this
# ------------------------------------------------------------------ #



def extract_rbps_from_tsv_directory(tsv_dir: str, cell: str) -> list:
    rbps = set()
    for fn in os.listdir(tsv_dir):
        if not fn.startswith(cell):
            continue
        if "control" in fn:
            continue
        if not (fn.endswith(".tsv") or fn.endswith(".tsv.gz")):
            continue
        parts = fn.split("_")
        if len(parts) >= 3 and parts[2].startswith("eCLIP"):  # sanity
            rbps.add(parts[1])
    return sorted(rbps)

def read_tsv_generator(path: str) -> Iterable[Tuple[str, list]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            yield row[0], list(map(int, row[1:]))

def calculate_rpm(counts: Iterable[int], total_reads: int) -> np.ndarray:
    if total_reads <= 0:
        total_reads = 1
    arr = np.asarray(counts, dtype=np.float32)
    return (arr / float(total_reads)) * 1_000_000.0

def get_total_reads(bam_path: str) -> int:
    with pysam.AlignmentFile(bam_path, "rb") as bf:
        return int(bf.mapped)

def read_RNAseq(rnaseq_tsv: str) -> Set[str]:
    valid = set()
    with open(rnaseq_tsv) as fh:
        for line in fh:
            parts = line.rstrip().split("\t")
            if len(parts) >= 6 and "ENST" in parts[1] and float(parts[5]) > 0.3:
                valid.update(parts[1].split(","))
    return valid

def get_transcript_lengths(fasta: str) -> Dict[str, int]:
    return {rec.id.split("|")[0]: len(rec.seq)
            for rec in SeqIO.parse(fasta, "fasta")}

def extract_lncrna_transcripts(fasta_file: str) -> Set[str]:
    lnc = set()
    for record in SeqIO.parse(fasta_file, "fasta"):
        tid = record.id.split('|')[0]
        if "lncrna" in record.description.lower():
            lnc.add(tid)
    return lnc

def build_transcript_type_map(fasta_file: str) -> Dict[str, str]:
    """
    Return dict: tid -> {'lncrna','mrna','other'}
    Heuristics from FASTA description.
    """
    tmap: Dict[str,str] = {}
    for rec in SeqIO.parse(fasta_file, "fasta"):
        tid  = rec.id.split("|")[0]
        desc = rec.description.lower()
        if "lncrna" in desc or "lincRNA".lower() in desc:
            tmap[tid] = "lncrna"
        elif any(k in desc for k in ("mrna", "protein_coding", "protein coding", "pcrna")):
            tmap[tid] = "mrna"
        else:
            tmap[tid] = "other"
    return tmap

def filter_by_ttypes(universe_tids: Set[str],
                     tid_to_type: Dict[str,str],
                     allowed_types: Optional[Iterable[str]]) -> Set[str]:
    if allowed_types is None:
        return set(universe_tids)
    allowed = {t.strip().lower() for t in allowed_types}
    valid = {"mrna","lncrna","other"}
    allowed &= valid
    if not allowed:
        return set(universe_tids)
    return {tid for tid in universe_tids if tid_to_type.get(tid, "other") in allowed}

def filter_to_longest_transcripts(tlen: Dict[str,int],
                                  tx2gene: Dict[str,str],
                                  tids: Set[str]) -> Set[str]:
    gene_to_best = {}
    for tid in tids:
        gid = tx2gene.get(tid)
        L   = tlen.get(tid)
        if gid is None or L is None:
            continue
        best = gene_to_best.get(gid)
        if best is None or tlen[best] < L:
            gene_to_best[gid] = tid
    return set(gene_to_best.values())

def parse_peaks_minimal(file_path: str, allowed_rbps: Optional[Set[str]]) -> Tuple[Dict[str,str], Dict[str,Set[str]]]:
    """Returns tx2gene and rbps_for_tid (filtered to allowed_rbps if provided)."""
    tx2gene: Dict[str,str] = {}
    rbps_for_tid: Dict[str,Set[str]] = {}
    with open(file_path, 'r') as f:
        for line in f:
            fields = line.rstrip().split('\t')
            if not fields:
                continue
            tid = fields[0]
            gene_id = fields[2] if len(fields) > 2 else "NA"
            tx2gene[tid] = gene_id
            if len(fields) > 5:
                keep: Set[str] = set()
                for e in fields[5:]:
                    if not e or e == "None" or ":" not in e:
                        continue
                    rbp = e.split(":", 1)[0]
                    if (allowed_rbps is None) or (rbp in allowed_rbps):
                        keep.add(rbp)
                if keep:
                    rbps_for_tid[tid] = keep
    return tx2gene, rbps_for_tid

# ====================== Replicate merging (RBP) ==================== #
def merge_two_rep_rpms_for_rbp(tsv1: str, bam1: str, tsv2: str, bam2: str,
                               tids_whitelist: Set[str]) -> Dict[str, np.ndarray]:
    """Return tid -> merged RPM (float32) for ONE RBP, restricted to tids_whitelist."""
    if not (os.path.exists(tsv1) and os.path.exists(tsv2) and os.path.exists(bam1) and os.path.exists(bam2)):
        return {}

    n1 = get_total_reads(bam1)
    n2 = get_total_reads(bam2)

    d1: Dict[str, list] = {}
    for tid, counts in read_tsv_generator(tsv1):
        if tid in tids_whitelist:
            d1[tid] = counts

    merged: Dict[str, np.ndarray] = {}

    for tid, counts2 in read_tsv_generator(tsv2):
        if tid not in tids_whitelist:
            continue
        c1 = d1.get(tid)
        if c1 is None:
            rpm2 = calculate_rpm(counts2, n2)
            merged[tid] = rpm2
            continue
        L = max(len(c1), len(counts2))
        if len(c1) < L:       c1 = c1 + [0]*(L-len(c1))
        if len(counts2) < L:  counts2 = counts2 + [0]*(L-len(counts2))
        rpm1 = calculate_rpm(c1, n1)
        rpm2 = calculate_rpm(counts2, n2)
        tot  = float(max(n1 + n2, 1))
        merged[tid] = ((rpm1 * n1) + (rpm2 * n2)) / tot

    # tids present only in replicate 1
    for tid in (set(d1.keys()) - set(merged.keys())):
        rpm1 = calculate_rpm(d1[tid], n1)
        merged[tid] = rpm1

    return merged

# ====================== Control track loading ====================== #
def load_control_rpm_for_rbp(control_tsv_dir: Optional[str],
                             control_bam_dir: Optional[str],
                             cell: str, rbp: str,
                             tids_whitelist: Set[str]) -> Dict[str, np.ndarray]:
    """
    Load control counts for THIS RBP only (expected filenames):
      {cell}_{rbp}_eCLIP_GRCh38_control.tsv / .bam
    Returns tid -> RPM vector (float32); missing returns {}.
    """
    if not control_tsv_dir or not control_bam_dir:
        return {}

    cf = os.path.join(control_tsv_dir, f"{cell}_{rbp}_eCLIP_GRCh38_control.tsv")
    cb = os.path.join(control_bam_dir, f"{cell}_{rbp}_eCLIP_GRCh38_control.bam")
    if not (os.path.exists(cf) and os.path.exists(cb)):
        return {}

    cr = get_total_reads(cb)
    out: Dict[str, np.ndarray] = {}
    for tid, cnt in read_tsv_generator(cf):
        if tid in tids_whitelist and sum(cnt) > 0:
            out[tid] = calculate_rpm(cnt, cr)
    return out

# ======================== Ideal track variants ===================== #
def ideal_track(avg: np.ndarray, ctrl: np.ndarray,
                method: str = "sigmoid",
                beta: float = 5.0, theta: float = 0.85) -> np.ndarray:
    """
    avg, ctrl: float32 arrays aligned to same length.
    methods:
      - 'logratio' (default): clip(log2((avg+1)/(ctrl+1)), 0, inf)
      - 'diff':      clip(avg - ctrl, 0, inf)
      - 'sigmoid':   clip((avg - ctrl) * sigmoid(beta * ((avg - ctrl) - theta)), 0, inf)
      - 'raw':       clip(avg, 0, inf)
    """
    if method == "diff":
        diff = avg - ctrl
        return np.clip(diff, 0, None)
    elif method == "sigmoid":
        diff = avg - ctrl
        return np.clip(diff * expit(beta * (diff - theta)), 0, None)
    elif method == "raw":
        return np.clip(avg, 0, None)
    # default: logratio with +1 pseudo-count
    ratio = (avg + 1.0) / (ctrl + 1.0)
    with np.errstate(divide='ignore'):
        lr = np.log2(ratio, dtype=np.float32) if hasattr(np, "log2") else (np.log(ratio)/np.log(2.0))
    return np.clip(lr.astype(np.float32, copy=False), 0, None)

# =========================== Main builder ========================== #
def create_mmap_with_multi_tracks(*,
                                  fasta_file: str,
                                  tsv_dir: str,
                                  bam_dir: str,
                                  output_dir: str,
                                  valid_tx: Optional[Set[str]],
                                  cell: str,
                                  seed: int,
                                  cluster_file: str,
                                  rbp_list: Optional[list]=None,
                                  peaks_file: Optional[str]=None,
                                  remove_isoforms: bool=False,
                                  ttypes=None,
                                  control_tsv_dir: Optional[str]=None,
                                  control_bam_dir: Optional[str]=None,
                                  ideal_method: str="logratio",
                                  ideal_beta: float=5.0,
                                  ideal_theta: float=0.85,
                                  pos_sum_threshold: float=0.0,
                                  neg_sum_threshold: float=0.0,
                                  neg_ratio: float=0.0,
                                  total_samples_per_rbp: int=0):

    random.seed(seed)

    out_dir = os.path.join(output_dir, cell)
    os.makedirs(out_dir, exist_ok=True)

    # 1) FASTA lengths
    tlen = get_transcript_lengths(fasta_file)
    tid_to_type = build_transcript_type_map(fasta_file)

    # 2) RBPs universe
    all_rbps = rbp_list or extract_rbps_from_tsv_directory(tsv_dir, cell)
    allowed_rbps = set(all_rbps)

    # 3) Peaks-first, lncRNA/isoform pruning
    if peaks_file:
        tx2gene, rbps_for_tid = parse_peaks_minimal(peaks_file, allowed_rbps=allowed_rbps)
        universe = set(tlen.keys())

        if remove_isoforms:
            longest = filter_to_longest_transcripts(tlen, tx2gene, universe)
            universe = longest
            tlen = {tid: tlen[tid] for tid in universe}

        universe = filter_by_ttypes(universe, tid_to_type, ttypes)
        tlen = {tid: tlen[tid] for tid in universe}
        tids_with_any_peak = set(rbps_for_tid.keys()) & universe
    else:
        tx2gene, rbps_for_tid = {}, {}
        universe = set(tlen.keys())
        universe = filter_by_ttypes(universe, tid_to_type, ttypes)
        tlen = {tid: tlen[tid] for tid in universe}
        tids_with_any_peak = set(tlen.keys())

    # 4) RNA-seq filter (optional)
    keep_tx = (set(valid_tx) & set(tlen.keys())) if (valid_tx is not None) else set(tlen.keys())
    keep_tx &= tids_with_any_peak

    # 5) Clusters & splits
    df = (pd.read_csv(cluster_file, sep="\t", names=["rep", "member"])
            .assign(member=lambda d: d.member.str.split("|").str[0],
                    rep   =lambda d: d.rep.str.split("|").str[0]))
    df = df[df.member.isin(keep_tx)]

    reps = df.rep.unique().tolist()
    random.shuffle(reps)
    n = len(reps)
    trainR = set(reps[:int(0.8*n)])
    valR   = set(reps[int(0.8*n):int(0.9*n)])
    testR  = set(reps[int(0.9*n):])

    df["split"] = df.rep.apply(lambda r: "train" if r in trainR else ("val" if r in valR else "test"))
    train_tx, val_tx, test_tx = (set(df[df.split==s].member) for s in ["train","val","test"])
    all_split_tx = train_tx | val_tx | test_tx

    # Prepare metadata CSVs (headers)
    meta_cols = ["TranscriptID", "Position", "RBP Name", "Sum", "Label"]
    meta_all_path  = f"{out_dir}/{cell}_all_index.csv"
    meta_train_path= f"{out_dir}/{cell}_train_index.csv"
    meta_val_path  = f"{out_dir}/{cell}_val_index.csv"
    meta_test_path = f"{out_dir}/{cell}_test_index.csv"
    for pth in [meta_all_path, meta_train_path, meta_val_path, meta_test_path]:
        with open(pth, "w") as f:
            f.write(",".join(meta_cols) + "\n")

    # Logging counters
    missing_lengths    = 0
    missing_in_control = 0  # counted even if we substitute zeros
    missing_in_rbps    = 0
    missing_in_both    = 0
    empty_multi_track  = 0  # not used here but kept for parity
    yielded            = 0

    pos_counter = 0  # streaming index

    def write_meta(csv_path, tid, pos, rbp, s, label):
        with open(csv_path, "a") as f:
            f.write(f"{tid},{pos},{rbp},{s},{label}\n")

    # --------------------- Sample generator ---------------------- #
    def sample_generator():
        nonlocal pos_counter, yielded
        nonlocal missing_lengths, missing_in_control, missing_in_rbps, missing_in_both, empty_multi_track

        for rbp in all_rbps:
            # POSITIVE pool:
            #   - if peaks_file: only tids where this RBP has ≥1 peak in peaks TSV
            #   - else: all transcripts in split universe
            if peaks_file:
                pos_pool = {tid for tid, rset in rbps_for_tid.items() if rbp in rset}
                pos_pool &= all_split_tx
            else:
                pos_pool = set(all_split_tx)

            # Load merged signal/control for ALL split tids (so we can compute pos/neg uniformly)
            br1  = os.path.join(tsv_dir, f"{cell}_{rbp}_eCLIP_GRCh38_br1.tsv.gz")
            br2  = os.path.join(tsv_dir, f"{cell}_{rbp}_eCLIP_GRCh38_br2.tsv.gz")
            bam1 = os.path.join(bam_dir, f"{cell}_{rbp}_eCLIP_GRCh38_br1.bam")
            bam2 = os.path.join(bam_dir, f"{cell}_{rbp}_eCLIP_GRCh38_br2.bam")


            merged_all = merge_two_rep_rpms_for_rbp(
                br1, bam1, br2, bam2, tids_whitelist=all_split_tx
            )
            if not merged_all:
                continue

            ctrl_map_all = load_control_rpm_for_rbp(
                control_tsv_dir, control_bam_dir, cell, rbp, tids_whitelist=all_split_tx
            )

            # Collect candidates
            pos_candidates = []  # (tid, ideal_vec, split, sum)
            neg_candidates = []  # (tid, ideal_vec, split, sum)

            for tid in sorted(all_split_tx):
                L = tlen.get(tid)
                if L is None:
                    missing_lengths += 1
                    continue
                if L > SEQ_LEN_CAP:
                    continue

                avg  = merged_all.get(tid, None)
                ctrl = ctrl_map_all.get(tid, None)

                if avg is None and ctrl is None:
                    missing_in_both += 1
                    continue
                elif avg is None:
                    # Need eCLIP to form meaningful example
                    missing_in_rbps += 1
                    continue
                elif ctrl is None:
                    # substitute zeros
                    missing_in_control += 1

                # pad/trim
                avg_v = np.asarray(avg, dtype=np.float32)
                if avg_v.shape[0] < L:
                    a = np.zeros((L,), dtype=np.float32); a[:avg_v.shape[0]] = avg_v
                    avg_v = a
                else:
                    avg_v = avg_v[:L]

                if ctrl is None:
                    ctrl_v = np.zeros((L,), dtype=np.float32)
                else:
                    cv = np.asarray(ctrl, dtype=np.float32)
                    if cv.shape[0] < L:
                        z = np.zeros((L,), dtype=np.float32); z[:cv.shape[0]] = cv
                        ctrl_v = z
                    else:
                        ctrl_v = cv[:L]

                ideal = ideal_track(avg_v, ctrl_v, method=ideal_method, beta=ideal_beta, theta=ideal_theta)
                s = float(ideal.sum())

                # split name
                if   tid in train_tx: split_name = "train"
                elif tid in val_tx:   split_name = "val"
                else:                 split_name = "test"

                # Thresholds ALWAYS active in both mode

                has_peak = (peaks_file is not None) and (tid in pos_pool)
                high_sum = (s > pos_sum_threshold)

                if has_peak or high_sum:
                    pos_candidates.append((tid, ideal, split_name, s))

                if (not has_peak) and (s <= neg_sum_threshold):
                    neg_candidates.append((tid, ideal, split_name, s))



            # Decide emissions
            emitted_pos = 0
            emitted_neg = 0

            if total_samples_per_rbp > 0:
                # Fixed total per RBP, split by neg_ratio (no backfill by default)
                neg_target = min(int(total_samples_per_rbp * neg_ratio), len(neg_candidates))
                pos_target = min(total_samples_per_rbp - neg_target, len(pos_candidates))

                random.shuffle(pos_candidates)
                random.shuffle(neg_candidates)

                for tid, ideal, split_name, s in pos_candidates[:pos_target]:
                    write_meta(meta_all_path, tid, pos_counter, rbp, s, 1)
                    if split_name == "train": write_meta(meta_train_path, tid, pos_counter, rbp, s, 1)
                    elif split_name == "val": write_meta(meta_val_path,   tid, pos_counter, rbp, s, 1)
                    else:                     write_meta(meta_test_path,  tid, pos_counter, rbp, s, 1)
                    pos_counter += 1; yielded += 1; emitted_pos += 1
                    yield ideal[:, None]

                for tid, ideal, split_name, s in neg_candidates[:neg_target]:
                    write_meta(meta_all_path, tid, pos_counter, rbp, s, 0)
                    if split_name == "train": write_meta(meta_train_path, tid, pos_counter, rbp, s, 0)
                    elif split_name == "val": write_meta(meta_val_path,   tid, pos_counter, rbp, s, 0)
                    else:                     write_meta(meta_test_path,  tid, pos_counter, rbp, s, 0)
                    pos_counter += 1; yielded += 1; emitted_neg += 1
                    yield ideal[:, None]

            else:
                # Proportional mode (legacy): emit ALL positives, then negatives = floor(positives * neg_ratio)
                random.shuffle(pos_candidates)
                for tid, ideal, split_name, s in pos_candidates:
                    write_meta(meta_all_path, tid, pos_counter, rbp, s, 1)
                    if split_name == "train": write_meta(meta_train_path, tid, pos_counter, rbp, s, 1)
                    elif split_name == "val": write_meta(meta_val_path,   tid, pos_counter, rbp, s, 1)
                    else:                     write_meta(meta_test_path,  tid, pos_counter, rbp, s, 1)
                    pos_counter += 1; yielded += 1; emitted_pos += 1
                    yield ideal[:, None]

                if neg_ratio > 0.0 and emitted_pos > 0 and len(neg_candidates) > 0:
                    want_neg = min(int(emitted_pos * neg_ratio), len(neg_candidates))
                    for tid, ideal, split_name, s in random.sample(neg_candidates, want_neg):
                        write_meta(meta_all_path, tid, pos_counter, rbp, s, 0)
                        if split_name == "train": write_meta(meta_train_path, tid, pos_counter, rbp, s, 0)
                        elif split_name == "val": write_meta(meta_val_path,   tid, pos_counter, rbp, s, 0)
                        else:                     write_meta(meta_test_path,  tid, pos_counter, rbp, s, 0)
                        pos_counter += 1; yielded += 1; emitted_neg += 1
                        yield ideal[:, None]

    # Build mmap
    RaggedMmap.from_generator(out_dir=out_dir,
                              sample_generator=sample_generator(),
                              batch_size=512,
                              verbose=True)

    # Print summary
    print("\nTrack Construction Summary:")
    print(f"   Successfully yielded:      {yielded}")
    print(f"   Missing transcript lengths:{missing_lengths}")
    print(f"   Missing in CONTROL only:   {missing_in_control}  (zeros substituted)")
    print(f"   Missing in RBP(s) only:    {missing_in_rbps}")
    print(f"   Missing in BOTH:           {missing_in_both}")

    # Quick final split sizes from all_index.csv
    meta_all = pd.read_csv(f"{out_dir}/{cell}_all_index.csv")
    print("\nFinal split sizes (by TranscriptID membership):")
    for name, subset in [("Train", train_tx), ("Val", val_tx), ("Test", test_tx)]:
        print(f"  {name:5}: {meta_all.TranscriptID.isin(subset).sum():>6}")

# =============================== CLI ============================== #
def main():
    p = argparse.ArgumentParser("Create RaggedMmap for RBP tracks (peaks-aware, streaming, control-aware)")
    p.add_argument("tsv_dir")
    p.add_argument("bam_dir")
    p.add_argument("output_dir")
    p.add_argument("fasta_file")
    p.add_argument("cell_line")
    p.add_argument("random_seed", type=int)
    p.add_argument("cluster_file")
    p.add_argument("rnaseq_tsv", nargs="?", default=None,
                   help="Optional RNA-seq TSV; if provided, filter transcripts by TPM>1")
    p.add_argument("--rbps", default=None,
                   help="Comma-separated list of RBPs (default: all found in tsv_dir for cell)")
    p.add_argument("--ttype", default=None,
                   help="Comma-separated transcript types to include: mrna,lncrna,other")
    p.add_argument("--peaks_file", default=None,
                   help="TSV with peaks (tid, ..., gene_id, ..., entries from col 6+)")
    p.add_argument("--remove_isoforms", action="store_true",
                   help="If --peaks_file is set, keep only the longest transcript per gene (global)")

    # Control (optional)
    p.add_argument("--control_tsv_dir", default=None, help="Directory with {cell}_{rbp}_eCLIP_GRCh38_control.tsv")
    p.add_argument("--control_bam_dir", default=None, help="Directory with {cell}_{rbp}_eCLIP_GRCh38_control.bam")

    # Ideal track options
    p.add_argument("--ideal_method", default="sigmoid", choices=["logratio","diff","sigmoid","raw"])
    p.add_argument("--ideal_beta", type=float, default=5.0)
    p.add_argument("--ideal_theta", type=float, default=0.85)

    # NEW: thresholds + ratio + total per-RBP
    p.add_argument("--pos_sum_threshold", type=float, default=0.0,
                   help="Emit a POSITIVE only if ideal-sum > this value (default: 0)")
    p.add_argument("--neg_sum_threshold", type=float, default=0.0,
                   help="A NEGATIVE candidate must have ideal-sum <= this value (default: 0)")
    p.add_argument("--neg_ratio", type=float, default=0.0,
                   help="Fraction of NEGATIVES among selected samples (0..1). Used with --total_samples_per_rbp; in proportional mode, negatives = floor(#positives * neg_ratio).")
    p.add_argument("--total_samples_per_rbp", type=int, default=0,
                   help="If >0, cap total samples PER RBP and split by --neg_ratio. If 0, use proportional mode.")

    # Back-compat alias for old --sum_threshold (maps to positive threshold)
    p.add_argument("--sum_threshold", type=float, default=None,
                   help="[DEPRECATED] Alias for --pos_sum_threshold")

    args = p.parse_args()

    # Back-compat
    if args.sum_threshold is not None:
        args.pos_sum_threshold = args.sum_threshold

    # Basic validation
    if not (0.0 <= args.neg_ratio <= 1.0):
        raise SystemExit("--neg_ratio must be in [0,1]")

    ttypes = None
    if args.ttype:
        ttypes = [t.strip().lower() for t in args.ttype.split(",") if t.strip()]

    valid_tx = read_RNAseq(args.rnaseq_tsv) if args.rnaseq_tsv else None
    rbp_list = [r.strip() for r in args.rbps.split(",")] if args.rbps else None

    create_mmap_with_multi_tracks(
        fasta_file   = args.fasta_file,
        tsv_dir      = args.tsv_dir,
        bam_dir      = args.bam_dir,
        output_dir   = args.output_dir,
        valid_tx     = valid_tx,
        cell         = args.cell_line,
        seed         = args.random_seed,
        cluster_file = args.cluster_file,
        rbp_list     = rbp_list,
        peaks_file   = args.peaks_file,
        remove_isoforms = args.remove_isoforms,
        ttypes       = ttypes,
        control_tsv_dir = args.control_tsv_dir,
        control_bam_dir = args.control_bam_dir,
        ideal_method = args.ideal_method,
        ideal_beta   = args.ideal_beta,
        ideal_theta  = args.ideal_theta,
        pos_sum_threshold = args.pos_sum_threshold,
        neg_sum_threshold = args.neg_sum_threshold,
        neg_ratio         = args.neg_ratio,
        total_samples_per_rbp = args.total_samples_per_rbp,
    )

if __name__ == "__main__":
    main()
