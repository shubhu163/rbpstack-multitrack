import csv
import pysam
import gzip
import numpy as np
import os
import sys

def parse_attributes(attributes):
    """ Parse attributes from a GTF line. """
    return {key: value.strip('"') for key, value in
            (item.strip().split(' ') for item in attributes.strip(';').split(';') if item)}

def extract_transcript_info(gtf_file):
    """ Extract and store transcript information from a GTF file. """
    transcripts = {}
    with gzip.open(gtf_file, 'rt') as file:
        for line in file:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue
            if parts[2] == "exon":
                info = parse_attributes(parts[8])
                transcript_id = info['transcript_id']
                if transcript_id not in transcripts:
                    transcripts[transcript_id] = {
                        'chrom': parts[0],
                        'strand': parts[6],
                        'exons': []
                    }
                transcripts[transcript_id]['exons'].append((int(parts[3]) - 1, int(parts[4]) - 1))  # Add exon coordinates
    return transcripts

def calculate_coverage(bam_file, transcripts, valid_contigs, sequence_lengths,total_reads,legacy_minus=False):
    """ Calculate coverage for each transcript based on BAM file alignments. """
    bam = pysam.AlignmentFile(bam_file, "rb")
    coverage_by_transcript = {}
    discrepancies = []

    for transcript_id, details in transcripts.items():
        if details['chrom'] not in valid_contigs:
            continue

        # Reverse the whole spliced vector once in adjust_coverage. Legacy jobs also reversed exon order.
        exons = sorted(details['exons'], key=lambda x: x[0], reverse=legacy_minus and (details['strand'] == '-'))
        total_length = sum(exon[1] - exon[0] + 1 for exon in exons)

        # Compare with FASTA-derived length
        fasta_length = sequence_lengths.get(transcript_id, None)
        if fasta_length is not None and total_length != fasta_length:
            discrepancies.append((transcript_id, total_length, fasta_length))

        coverage = np.zeros(total_length, dtype=int)
        current_position = 0
        unique_reads = set()

        for exon in exons:
            for pileupcolumn in bam.pileup(details['chrom'], exon[0], exon[1] + 1, min_base_quality=0):
                if exon[0] <= pileupcolumn.pos <= exon[1]:
                    index = current_position + (pileupcolumn.pos - exon[0])
                    if index < total_length:
                        for pileupread in pileupcolumn.pileups:
                            if not pileupread.is_del and not pileupread.is_refskip:
                                read = pileupread.alignment
                                unique_reads.add(read.query_name)
                                adjust_coverage(read, details['strand'], index, coverage, total_length)
            current_position += exon[1] - exon[0] + 1

        if len(unique_reads) >= int(total_reads):
            coverage_by_transcript[transcript_id] = coverage

    bam.close()
    if discrepancies:
        for disc in discrepancies:
            print(f"Length discrepancy: Transcript ID {disc[0]} - GTF length {disc[1]}, FASTA length {disc[2]}")
    return coverage_by_transcript

def adjust_coverage(read, transcript_strand, index, coverage, total_length):
    """ Adjust coverage based on read alignment, handling reverse strand orientation. """
    read_strand = '-' if read.is_reverse else '+'
    if read_strand == transcript_strand:
        if transcript_strand == '-':
            index = total_length - index - 1
        coverage[index] += 1

def write_coverage_to_tsv(coverage_by_transcript, output_file):
    """ Write coverage data to a TSV file. """
    with open(output_file, 'w') as file:
        writer = csv.writer(file, delimiter='\t')
        print(f"Successfully wrote to {output_file}")
        for transcript_id, coverage in coverage_by_transcript.items():
            row = [transcript_id] + list(coverage)
            writer.writerow(row)
