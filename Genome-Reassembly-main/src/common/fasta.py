"""fasta.py -- the FASTA reader used across the scripts.

Matches the per-script loops (cut_ml.py, random_cuts.py, break_contigs.py, homology_features.py, end_multiplicity_labels.py,
flank_repeat_prob.read_fasta): name = header line[1:].split()[0]; sequence = "".join(line.strip() for its lines), upper-cased
only with upper=True (cut_ml.py / random_cuts.py do; the others do not). Lines before the first header are dropped.
"""


def read_fasta(path, upper=False, int_ids=False, headers=False, legacy_last=True):
    """-> (names, seqs), or (names, seqs, header_lines) with headers=True (the raw '>' line incl. newline, as cut_ml.py keeps
    for its multi= tag). int_ids=True: names are int(...) (homology_features.py / end_multiplicity_labels.py).
    legacy_last=True (cut_ml.py, break_contigs.py, homology_features.py, random_cuts.py): the last sequence is appended
    unconditionally, so a file without any header gives names == [] and seqs == [""]. legacy_last=False
    (flank_repeat_prob.read_fasta): only when a header was seen. For a FASTA that starts with a header both are the same."""
    names, seqs, hdrs, buf, cur = [], [], [], [], None
    fin = (lambda b: "".join(b).upper()) if upper else "".join
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur is not None:
                    seqs.append(fin(buf))
                cur = line; buf = []
                nm = line[1:].split()[0]
                names.append(int(nm) if int_ids else nm); hdrs.append(line)
            else:
                buf.append(line.strip())
    if legacy_last or cur is not None:
        seqs.append(fin(buf))
    return (names, seqs, hdrs) if headers else (names, seqs)


def fasta_dict(path, upper=False, int_ids=False):
    """{name: seq} (end_multiplicity_labels.py style; a repeated name keeps its last record)."""
    names, seqs = read_fasta(path, upper=upper, int_ids=int_ids, legacy_last=False)
    return dict(zip(names, seqs))


def concat_with_separators(path, sep):
    """All sequence lines (stripped) concatenated as bytes, each header line replaced by `sep` (str); streamed, no list of
    lines. Same bytes as end_multiplicity_labels.py's  "".join("N" * K if header else line.strip() ...).encode()."""
    out = bytearray(); sepb = sep.encode()
    with open(path) as fh:
        for line in fh:
            out += sepb if line.startswith(">") else line.strip().encode()
    return bytes(out)
