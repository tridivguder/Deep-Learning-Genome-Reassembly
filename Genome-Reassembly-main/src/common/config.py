"""config.py -- tiny loader for <repo>/config.yaml (E7). Not used by any existing script yet.

    from common import config;  C = config.load();  C["split"]["block_size"]  -> 5000000
load() reads config.yaml with PyYAML; without PyYAML (or without the file) it returns a copy of DEFAULTS, the same values built in.
tests/test_common.py checks that DEFAULTS == config.yaml and that both equal the constants the code actually uses.
"""
import copy
import os

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "config.yaml")

DEFAULTS = {
    "graph": {"k": 31, "bcalm_abundance_min": {"7x": 2, "21x": 3, "42x": 4},
              "label_min_cov": {"7x": 0.7, "21x": 0.9, "42x": 0.7}, "label_min_len": 64},
    "split": {"block_size": 5000000, "n_groups": 5, "rule": "(pos // 5_000_000) % 5",
              "fixed_split": {"test_group": 4, "val_group": 3},
              "cv": "fold f: test = group f, val = group (f-1) % 5, train = the rest"},
    "quast": {"flags": ["--min-contig", "100", "--fast"], "reference": "genome.fasta"},
    "corrector": {"window": 64, "step": 16, "cand_max": 3, "thresholds": [0.3, 0.5, 0.7]},
    "seeds": [0, 1, 2, 3, 4],
    "depth_transfer": {"train": "21x", "shift": {"42x": 0.658, "7x": -0.840}},
    "conda_envs": {"gnn": "gnn", "base": "base", "quast": "quast", "mega": "mega", "metamic": "metamic"},
    "paths": {"work": "~/work", "genome": "genome.fasta", "rmsk": "rmsk_chr14.txt", "minimap2_preset": "work42/preset.txt",
              "reads_42x": ["work42/frag_1.fastq", "work42/frag_2.fastq"], "reads_21x": ["sub21_1.fastq", "sub21_2.fastq"],
              "unitigs": {"21x": "reads21.unitigs.fa", "42x": "work42/reads42.unitigs.fa"},
              "graphs": {"7x": "graph_7x_cov70", "21x": "graph_21x", "42x": "graph_42x_cov70"},
              "megahit_contigs": {"21x": "megahit_21x/final.contigs.fa", "42x": "megahit_42x/final.contigs.fa"},
              "corrector_dirs": {"21x": "assembly_break_ml_21x", "42x": "assembly_break_ml2"}},
}


def load(path=None):
    """-> dict. config.yaml via PyYAML if both are available, else a copy of DEFAULTS."""
    path = path or PATH
    try:
        import yaml
    except ImportError:
        return copy.deepcopy(DEFAULTS)
    if not os.path.exists(path):
        return copy.deepcopy(DEFAULTS)
    with open(path) as fh:
        return yaml.safe_load(fh)
