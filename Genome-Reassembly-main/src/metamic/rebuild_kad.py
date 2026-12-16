import os, sys
sys.argv = ["KAD_cal", "--bam", "aln.bam", "--contig", "../megahit_42x/final.contigs.fa", "--output", ".", "--thread", "4"]
from metaMIC import KAD_cal as K
os.system = lambda cmd: 0      # reuse existing jellyfish counts and split files
K.main()
