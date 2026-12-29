import pysam, sys, os
from Bio import SeqIO
from random import sample, randint
from math import ceil, floor

def main():
    usage = "Usage: " + sys.argv[0] + " <peak bed file list> <transcript gtf>"

    if len(sys.argv) != 3:
        print(usage)
        exit()

    bed_file_list = sys.argv[1]
    transcriptome_gtf = sys.argv[2]

    rbp_data = read_rbp_peaks(bed_file_list)
    transcripts,transcript_info = read_transcriptome_gtf(transcriptome_gtf)

    param = {}
    prefix = os.path.splitext(os.path.basename(bed_file_list))[0]
    param['out_base'] = prefix + "_ENCORE"

    process_peak_data(param,rbp_data,transcripts,transcript_info)

#######################
# TRANSCRIPTOME TOOLS #
#######################

def parse_attr(attr): #4
    data = {}
    for term in attr.split(';'):
        term = term.strip()
        if term:
            key,val = term.split()
            val = val.strip('"')
            data[key] = val
    return data

def read_transcriptome_gtf(transcriptome_gtf): #3
    transcripts = {}
    transcript_info = {}
    print("reading:", transcriptome_gtf, flush=True)
    with open(transcriptome_gtf) as F:
        for line in F:
            if not line.startswith('#'):
                chrom,source,seqtype,start,end,score,strand,phase,attr = line.strip().split('\t')
                if seqtype == 'transcript':
                    attr_dict = parse_attr(attr)
                    transcript_id = attr_dict['transcript_id']
                    gene_id = attr_dict['gene_id']
                    transcript_name = attr_dict['transcript_name']
                    gene_name = attr_dict['gene_name']
                    transcript_type = attr_dict['transcript_type']
                    # if attr_dict['transcript_support_level']:tsl=attr_dict['transcript_support_level']
                    # else: tsl="NA"
                    if transcript_id not in transcript_info:
                        transcript_info[transcript_id] = (transcript_name,gene_id,gene_name,transcript_type,strand)

                elif seqtype == 'exon':
                    transcript_id = parse_attr(attr)["transcript_id"]
                    if chrom not in transcripts:
                        transcripts[chrom] = {}
                    if transcript_id not in transcripts[chrom]:
                        transcripts[chrom][transcript_id] = []
                    transcripts[chrom][transcript_id].append((int(start),int(end),strand))
    print("done reading GTF",flush=True)
    return transcripts,transcript_info


#######################
# BAM/RBP READS TOOLS #
#######################

def read_rbp_peaks(bed_file_list): #1
    data = {}
    with open(bed_file_list) as F:
        for line in F:
            bed_file = line.strip()
            file_base = os.path.splitext(os.path.basename(bed_file))[0]
            rbp_id = file_base.split('_peaks')[0]
            print("loading:",rbp_id,bed_file,flush=True)
            data[rbp_id] = read_bed_file(bed_file)
    return data

def read_bed_file(bed_file): #2
    peaks = {}
    with open(bed_file) as F:
        for line in F:
            chrom,start,end,peak_name,score,strand,signal,pvalue,qvalue,peak = line.strip().split('\t')
            file_base = os.path.splitext(os.path.basename(bed_file))[0]
            name=file_base.split('_')[1]
            if chrom not in peaks:
                peaks[chrom]=[]
            peaks[chrom].append((int(start),int(end),name,round(float(signal),2),strand))
    return peaks


def process_peak_data(param,rbp_data,transcripts,transcript_info): #5
    out_base = param['out_base']
    out_file = out_base + ".txt"
    out_file = open(out_file,'w')
    found = {}
    for chrom in transcripts:
        print(chrom)
        for transcript_id in transcripts[chrom]:
            print(transcript_id)
            transcript_name,gene_id,gene_name,transcript_type,transcript_strand=transcript_info[transcript_id]
            transcript_map = build_transcript_map(sorted(transcripts[chrom][transcript_id]))
            peaks=[]
            for rbp_id in rbp_data:
                if chrom in rbp_data[rbp_id]:
                    for peak in rbp_data[rbp_id][chrom]:
                        start,end,peak_name,score,strand = peak
                        if transcript_strand == strand:
                            tstart,tend = map_peak_location(start,end,transcript_map)
                            if tend is not False:
                                peaks.append(peak_name+":"+str(tstart)+"-"+str(tend)+":"+str(score))
                                found[peak_name] = True
            if peaks:
                out_file.write("%s\t%s\t%s\t%s\t%s\t%s\n" % (transcript_id,transcript_name,gene_id,gene_name,transcript_type,'\t'.join(peaks)))
            else:
                out_file.write("%s\t%s\t%s\t%s\t%s\t%s\n" % (transcript_id,transcript_name,gene_id,gene_name,transcript_type,"None"))

    novel_peaks = {}
    for rbp_id in rbp_data:
        for chrom in transcripts:
            if chrom in rbp_data[rbp_id]:
                for peak in rbp_data[rbp_id][chrom]:
                    start,end,name,score,strand = peak
                    if name not in found:
                        if chrom not in novel_peaks:
                            novel_peaks[chrom] = {}
                        if strand not in novel_peaks[chrom]:
                            novel_peaks[chrom][strand] = []
                        novel_peaks[chrom][strand].append((name,start,end,score))

    #print("clustering novel peaks.")

    novel_loci = {}
    count = 0
    for chrom in novel_peaks:
        for strand in novel_peaks[chrom]:
            novel_peaks[chrom][strand].sort(key=lambda x:x[1])
            curr_end = -100
            for i in range(len(novel_peaks[chrom][strand])):
                name,start,end,score = novel_peaks[chrom][strand][i]
                if start <= curr_end:
                    novel_loci[count].append((name,start,end,strand,score))
                    curr_end = end
                else:
                    count += 1
                    novel_loci[count] = []
                    novel_loci[count].append((name,start,end,strand,score))
                    curr_end = end

        for i in sorted(list(novel_loci.keys())):
            peaks = novel_loci[i]
            pstart = peaks[0][1]
            pend = peaks[-1][2]
            pstrand = peaks[0][3]
            peak_id = chrom + ":" + str(pstart) + "-" + str(pend) + ":" + pstrand
            out_peaks = []
            for peak in novel_loci[i]:
                name,start,end,strand,score = peak
                if strand == '+':
                    out_peaks.append(name+":"+str(start-pstart)+"-"+str(end-pstart)+":"+str(score))
                else:
                    out_peaks.append(name+":"+str(pend-end)+"-"+str(pend-start)+":"+str(score))
            out_file.write("%s\t%s\t%s\t%s\t%s\t%s\n" % (peak_id,peak_id,"Novel"+str(i),"Novel"+str(i),"Unknown",'\t'.join(out_peaks)))


def build_transcript_map(exon_list): #6
    transcript_map = {}
    count = 0
    strand = exon_list[0][2]
    if strand == '+':
        for exon in exon_list:
            start,end,strand = exon
            for i in range(start-1,end):
                transcript_map[i] = count
                count += 1
    else:
        for exon in exon_list[::-1]:
            start,end,strand = exon
            for i in range(end-1,start-1-1,-1):
                transcript_map[i] = count
                count += 1
    return transcript_map

def map_peak_location(start,end,transcript_map): #7
    locations = []
    for pos in range(start,end):
        if pos in transcript_map:
            tpos = transcript_map[pos]
            locations.append(tpos)
    if locations:
        return min(locations),max(locations)
    else:
        return False,False

########
# MAIN #
########

if __name__ == "__main__": main()
