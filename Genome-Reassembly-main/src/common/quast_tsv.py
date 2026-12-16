"""quast_tsv.py -- QUAST report.tsv parser.

report.tsv: first row 'Assembly<TAB>asm1<TAB>asm2 ...', then one row per metric ('# misassemblies', 'N50', ...).
by_metric() is the frontier_summary.py / frontier.py / choose_threshold.py / cut_proxy.py / errors_by_length.py form
  r = list(csv.reader(open(p), delimiter="\t")); names = r[0][1:]; rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
by_assembly() is the make_assembly_table.py form: {f"{prefix}:{asm}": {metric: value}} (strict column indexing).
"""
import csv


def num(s):
    """'1,234' -> 1234.0 (frontier_summary.py / make_assembly_table.py)."""
    return float(str(s).replace(",", ""))


def read_rows(path):
    with open(path) as fh:
        return list(csv.reader(fh, delimiter="\t"))


def by_metric(path):
    """-> (names, rows) with rows[metric][assembly] = raw string value."""
    r = read_rows(path); names = r[0][1:]
    return names, {x[0]: dict(zip(names, x[1:])) for x in r[1:]}


def by_assembly(path, prefix=None, into=None):
    """-> {key: {metric: raw value}}, key = f"{prefix}:{asm}" (asm alone if prefix is None). into: a dict to update
    (make_assembly_table.py merges several NAME=report.tsv into one dict)."""
    r = read_rows(path); cols = r[0][1:]
    rep = {} if into is None else into
    for j, c in enumerate(cols):
        rep[c if prefix is None else f"{prefix}:{c}"] = {row[0]: row[1 + j] for row in r[1:]}
    return rep
