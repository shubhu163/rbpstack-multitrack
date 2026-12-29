def read_peaks(tsv_path: str):
    peaks = {}
    with open(tsv_path) as fh:
        for ln in fh:
            fields = ln.rstrip().split('\t')
            tid   = fields[0]
            peaks[tid] = [pk for pk in fields[5:] if pk != "None"]
    return peaks


def parse_peak_regions(peak_strings, selected_rbps):
    """
    Keep only peaks whose RBP ∈ selected_rbps.
    Returns list[(rbp,start,end,score)].
    """
    out = []
    for s in peak_strings:
        if ':' not in s:
            continue
        rbp, pos, score = s.split(':')
        if rbp not in selected_rbps:
            continue
        start, end = map(int, pos.split('-'))
        out.append((rbp, start, end, float(score)))
    return out
