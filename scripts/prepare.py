"""Stage indexed BAMs, generate counts and build a control-corrected mmap."""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import pysam
import rbp_track as tracks
from rbp_mmaps_mmseq_control import get_transcript_lengths, parse_peaks_minimal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'gtf', 'fasta', 'clusters', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--mode', choices=['peaks', 'all', 'both'], default='peaks')
    p.add_argument('--peaks', type=Path)
    p.add_argument('--cell', required=True)
    p.add_argument('--min-ip', type=int, default=100)
    p.add_argument('--ttype', choices=['lncrna', 'mrna'])
    p.add_argument('--legacy-minus', action='store_true', help='Reproduce historical minus-strand exon order')
    p.add_argument('--check', action='store_true', help='Only validate paths and BAM headers')
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9.-]+', a.cell) or a.cell in ('.', '..') or a.min_ip < 0:
        p.error('Invalid cell or read threshold')
    if a.mode != 'all' and not a.peaks:
        p.error('--peaks is required for peaks and both modes')
    for path in [a.gtf, a.fasta, a.clusters] + ([a.peaks] if a.mode != 'all' else []):
        if not path.is_file() or not path.stat().st_size:
            p.error(f'Missing or empty input: {path}')
    jobs = {}
    with a.manifest.open() as f:
        rows = csv.DictReader(f, delimiter='\t')
        if rows.fieldnames != ['rbp', 'br1', 'br2', 'control']:
            p.error('Expected columns rbp, br1, br2, control')
        for row in rows:
            rbp = row['rbp']
            if not re.fullmatch(r'[A-Za-z0-9.-]+', rbp) or rbp in jobs:
                p.error(f'Invalid or repeated RBP: {rbp}')
            files = {}
            for role in ('br1', 'br2', 'control'):
                path = (a.manifest.parent / row[role]).resolve(strict=True)
                with pysam.AlignmentFile(str(path), 'rb') as bam:
                    if bam.header.get('HD', {}).get('SO') == 'queryname':
                        p.error(f'Coordinate-sort {path} first')
                files[role] = path
            if len(set(files.values())) != 3:
                p.error(f'Reused BAM within {rbp}')
            jobs[rbp] = files
    if not jobs:
        p.error('Empty manifest')
    print(f'Validated inputs for {len(jobs)} RBPs')
    if a.check:
        return
    lengths = get_transcript_lengths(str(a.fasta))
    _, peaks = parse_peaks_minimal(str(a.peaks), set(jobs)) if a.mode != 'all' else ({}, {})
    tx = tracks.extract_transcript_info(str(a.gtf))
    with a.clusters.open() as f:
        members = {line.rstrip().split('\t')[1].split('|')[0] for line in f}
    eligible = members.intersection(tx, lengths)
    if not eligible:
        p.error('No matching GTF, FASTA and cluster IDs')
    missing = jobs.keys() - {r for t in eligible for r in peaks.get(t, ())} if peaks else set()
    if a.mode != 'all' and not peaks:
        p.error('No matching peaks')
    if missing:
        p.error(f'No matching peak/transcript/cluster for {missing}')
    a.out.mkdir(parents=True, exist_ok=False)
    work = a.out / 'tracks'
    work.mkdir()
    for rbp, files in jobs.items():
        subset = {t: tx[t] for t in eligible if a.mode != 'peaks' or rbp in peaks.get(t, ())}
        for role, src in files.items():
            bam = work / f'{a.cell}_{rbp}_eCLIP_GRCh38_{role}.bam'
            bam.symlink_to(src)
            index = Path(str(src) + '.bai')
            if index.is_file() and index.stat().st_mtime >= src.stat().st_mtime:
                Path(str(bam) + '.bai').symlink_to(index)
            else:
                pysam.index(str(bam))
            with pysam.AlignmentFile(str(bam), 'rb') as handle:
                if not handle.mapped:
                    p.error(f'No mapped reads in {src}')
                contigs = set(handle.references)
            if any(d['chrom'] not in contigs for d in subset.values()):
                p.error(f'Missing reference contigs in {src}')
            counts = tracks.calculate_coverage(str(bam), subset, contigs, lengths,
                                               0 if role == 'control' else a.min_ip, a.legacy_minus)
            tracks.write_coverage_to_tsv(counts, str(bam.with_suffix('.tsv')))
            del counts
    modes = ('peaks', 'all') if a.mode == 'both' else (a.mode,)
    for mode in modes:
        dest = a.out / mode if a.mode == 'both' else a.out
        cmd = [sys.executable, Path(__file__).with_name('rbp_mmaps_mmseq_control.py'),
               work, work, dest, a.fasta, a.cell, '42', a.clusters,
               '--control_tsv_dir', work, '--control_bam_dir', work,
               '--rbps', ','.join(sorted(jobs)), '--ideal_method', 'sigmoid']
        if mode == 'peaks':
            cmd.extend(['--peaks_file', a.peaks])
        if a.ttype:
            cmd.extend(['--ttype', a.ttype])
        subprocess.run(cmd, check=True)
        with (dest / a.cell / f'{a.cell}_all_index.csv').open() as f:
            seen = {row['RBP Name'] for row in csv.DictReader(f)}
        if jobs.keys() - seen:
            p.error(f'No retained samples for {jobs.keys() - seen}')


if __name__ == '__main__':
    main()
