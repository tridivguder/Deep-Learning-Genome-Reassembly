"""src/common -- shared helpers (E7): genomic-block split rule, FASTA reader, QUAST report.tsv parser, classification metrics.

Each function reproduces the code it was taken from (named in its docstring); tests/test_common.py checks that against the
existing scripts on synthetic data. Use it in NEW scripts; old scripts are migrated one at a time with an identical-output check.
Import with src/ on sys.path, e.g.  sys.path.insert(0, "<repo>/src");  from common import blocks, fasta, quast_tsv, metrics
"""
