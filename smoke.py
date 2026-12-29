"""Exercise the production runner with tiny synthetic inputs."""
import gzip
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pysam
from mmap_ninja import RaggedMmap

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    for name, start in [('a', 0), ('b', 0), ('c', 2)]:
        with pysam.AlignmentFile(str(d / name), 'wb', reference_names=['chr1'],
                                 reference_lengths=[50]) as bam:
            read = pysam.AlignedSegment()
            read.query_name = name
            read.query_sequence = 'AAAA'
            read.flag = 0
            read.reference_id = 0
            read.reference_start = start
            read.mapping_quality = 60
            read.cigarstring = '4M'
            bam.write(read)
            read.query_name = 'minus'
            read.flag = 16
            read.reference_start = 20
            bam.write(read)
    with gzip.open(d / 'gtf.gz', 'wt') as f:
        f.write('chr1\ttest\texon\t1\t6\t.\t+\t.\tgene_id "G"; transcript_id "T";\n')
        f.write('chr1\ttest\texon\t11\t12\t.\t-\t.\tgene_id "H"; transcript_id "U";\n')
        f.write('chr1\ttest\texon\t21\t24\t.\t-\t.\tgene_id "H"; transcript_id "U";\n')
        f.write('chr1\ttest\texon\t1\t6\t.\t+\t.\tgene_id "V"; transcript_id "V";\n')
    (d / 'fa').write_text('>T|lncRNA\nAAAAAA\n>U|lncRNA\nAAAAAA\n>V|lncRNA\nAAAAAA\n')
    (d / 'clusters').write_text('T\tT\nU\tU\nV\tV\n')
    (d / 'peaks').write_text('T\tt\tG\tg\tlncRNA\tR:1-4:3\nU\tu\tH\th\tlncRNA\tR:1-4:3\n')
    (d / 'manifest').write_text('rbp\tbr1\tbr2\tcontrol\nR\ta\tb\tc\n')
    subprocess.run([sys.executable, Path(__file__).resolve().parent / 'scripts/prepare.py',
                    '--cell', 'Test', '--manifest', 'manifest', '--gtf', 'gtf.gz',
                    '--fasta', 'fa', '--peaks', 'peaks', '--clusters', 'clusters',
                    '--out', 'out', '--mode', 'both', '--min-ip', '1', '--ttype', 'lncrna'], cwd=d, check=True)
    m = RaggedMmap(str(d / 'out/peaks/Test'))
    assert len(m) == 1
    np.testing.assert_allclose(m[0][:, 0], [5e5, 5e5, 0, 0, 0, 0])
    minus = (d / 'out/tracks/Test_R_eCLIP_GRCh38_br1.tsv').read_text().splitlines()
    assert 'U\t1\t1\t1\t1\t0\t0' in minus
    assert len(RaggedMmap(str(d / 'out/all/Test'))) == 2
    assert 'V,' in (d / 'out/all/Test/Test_all_index.csv').read_text()
    assert 'V,' not in (d / 'out/peaks/Test/Test_all_index.csv').read_text()
    print('PASS')
