"""test_common.py -- checks that src/common reproduces the existing implementations, on synthetic data.

The reference code is taken from the existing scripts themselves (source snippets cut out of the files and executed, or the
script run as a subprocess), so a later edit of a script that changes its behaviour makes this test fail.
Plain asserts, no pytest:   python tests/test_common.py      (needs numpy, pandas, scikit-learn; no torch, no data)
"""
import ast, os, subprocess, sys, tempfile, textwrap, types
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
sys.dont_write_bytecode = True
from common import blocks, fasta, metrics, quast_tsv  # noqa: E402


def text(rel):
    with open(os.path.join(SRC, rel)) as fh:
        return fh.read()


def snippet(rel, start, end):
    """Source of `rel` from the first line containing `start` up to (excluding) the first later line containing `end`."""
    lines = text(rel).splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if start in l)
    j = next(k for k in range(i + 1, len(lines)) if end in lines[k])
    return textwrap.dedent("".join(lines[i:j]))


def lines_with(rel, start, n):
    lines = text(rel).splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if start in l)
    return textwrap.dedent("".join(lines[i:i + n]))


def function(rel, name):
    src = text(rel); tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(src, node)


def run(code, **ns):
    ns.setdefault("np", np); ns.setdefault("pd", pd)
    exec(code, ns)
    return ns


rng = np.random.default_rng(0)
TMP = tempfile.mkdtemp(prefix="test_common_")
n_checks = 0


def check(cond, what):
    global n_checks
    assert cond, what
    n_checks += 1


# ---------------- blocks ----------------
pos = np.concatenate([rng.integers(-1, 120_000_000, 5000), [-1, 0, 4_999_999, 5_000_000, 24_999_999, 25_000_000]])
lab = rng.integers(-1, 2, len(pos))
for rel in ("graph/end_multiplicity_labels.py",):
    ns = run(lines_with(rel, "blk = (L.ref_pos.values // a.block_size) % 5", 2),
             L=types.SimpleNamespace(ref_pos=types.SimpleNamespace(values=pos)), a=types.SimpleNamespace(block_size=5_000_000), new=lab)
    check(np.array_equal(ns["split"], blocks.fixed_split(pos, lab)), rel + " split")
ns = run(lines_with("graph/node_labels_from_links.py", "blk = (L.ref_pos.values // 5_000_000) % 5", 2),
         L=types.SimpleNamespace(ref_pos=types.SimpleNamespace(values=pos)), new=lab)
check(np.array_equal(ns["split"], blocks.fixed_split(pos, lab)), "node_labels_from_links split")
bg = lines_with("graph/build_graph_and_labels.py", "b = (pos // args.block_size) % 5", 2)
for p in pos[:500]:
    if p < 0: continue
    ns = run(bg, pos=int(p), args=types.SimpleNamespace(block_size=5_000_000))
    check(ns["split"] == blocks.fixed_split(int(p), 1) == blocks.fixed_split(int(p)), "build_graph_and_labels split")
for bs, off in ((5_000_000, 0), (5_000_000, 2_500_000), (1_000_000, 123)):
    for p in pos[:300]:
        if p < 0: continue
        best = (0, 0, "+", int(p))
        ref = ((best[3] + off) // bs) % 5   # cut_ml.py: group[ci] = ((best[3] + a.block_offset) // a.block_size) % 5
        check(ref == blocks.block_group(int(p), bs, offset=off), "cut_ml group")
    check(np.array_equal(blocks.block_group(np.maximum(pos, 0), bs, offset=off), ((np.maximum(pos, 0) + off) // bs) % 5), "vector group")
for rel in ("models/block_cv_predictions.py", "models/cv_fast.py"):
    pass
fold_src = lines_with("models/block_cv_predictions.py", "fold = np.where(pos >= 0, (pos // args.block_size) % args.folds, -1)", 1)
for folds in (5, 3):
    args = types.SimpleNamespace(block_size=5_000_000, folds=folds)
    ns = run(fold_src, pos=pos.astype(np.int64), args=args)
    fold = ns["fold"]
    check(np.array_equal(fold, blocks.cv_fold(pos, 5_000_000, folds)), "block_cv fold")
    y = rng.integers(-1, 2, len(pos)); ok = ((y == 0) | (y == 1)) & (fold >= 0)
    for rel, start in (("models/block_cv_predictions.py", "v = (f - 1) % args.folds"), ("models/cv_fast.py", "v = (f - 1) % args.folds")):
        sp = lines_with(rel, start, 5)
        sp = sp.replace("np.full(len(y), -1, dtype=np.int64)", "np.full(len(y), -1, dtype=np.int64)")
        for f in range(folds):
            ns = run(sp, f=f, args=args, y=y, ok=ok, fold=fold)
            check(np.array_equal(ns["split"], blocks.cv_split(fold, ok, f, folds)), rel + " cv split")
    pf = rng.random((folds, len(pos))).astype(np.float32)
    ns = run(lines_with("models/block_cv_predictions.py", "final = prob_fold.mean(axis=0)", 3), prob_fold=pf.copy(), fold=fold)
    check(np.array_equal(ns["final"], blocks.heldout_prob(pf.copy(), fold)), "held-out prob")

# ---------------- fasta ----------------
fa = os.path.join(TMP, "x.fa")
with open(fa, "w", newline="") as fh:
    for i in range(300):
        L = int(rng.integers(0, 500))
        s = "".join(rng.choice(list("ACGTacgtNRn"), L))
        fh.write(f">{i * 7 + 3} len={L} multi={rng.random() * 9:.3f}" + ("\r\n" if i % 5 == 0 else "\n"))
        for k in range(0, L, 61):
            fh.write(s[k:k + 61] + ("  \n" if i % 7 == 0 else "\n"))
        if i % 11 == 0: fh.write("\n")
ns = run(snippet("assembly/cut_ml.py", "names, seqs, multi, buf, cur = [], [], [], [], None", "contigs\")"), a=types.SimpleNamespace(contigs=fa),
         re=__import__("re"))
nm, sq, hd = fasta.read_fasta(fa, upper=True, headers=True)
check(nm == ns["names"] and sq == ns["seqs"], "cut_ml reader (upper)")
ns = run(snippet("assembly/random_cuts.py", "names, seqs, buf, cur = [], [], [], None", "L = np.array"), a=types.SimpleNamespace(contigs=fa))
check((nm, sq) == (ns["names"], ns["seqs"]), "random_cuts reader")
ns = run(snippet("assembly/break_contigs.py", "names, seqs, buf, cur = [], [], [], None", "n_cut = 0"), a=types.SimpleNamespace(contigs=fa))
check(fasta.read_fasta(fa) == (ns["names"], ns["seqs"]), "break_contigs reader (no upper)")
ns = run(snippet("graph/homology_features.py", "ids, seqs, cur, buf = [], [], None, []", "ids = np.array"), a=types.SimpleNamespace(unitigs=fa))
check(fasta.read_fasta(fa, int_ids=True) == (ns["ids"], ns["seqs"]), "homology_features reader")
ns = run(function("assembly/flank_repeat_prob.py", "read_fasta"))
check(fasta.read_fasta(fa, legacy_last=False) == ns["read_fasta"](fa), "flank_repeat_prob.read_fasta")
ns = run(snippet("graph/end_multiplicity_labels.py", "seq = {}; cur = None; buf = []", "F = pd.read_csv"), a=types.SimpleNamespace(unitigs=fa))
check(fasta.fasta_dict(fa, int_ids=True) == ns["seq"], "end_multiplicity_labels unitig dict")
K = 31   # the pre-E4 end_multiplicity_labels.py reference concatenation
parts = []
for line in open(fa):
    parts.append("N" * K if line.startswith(">") else line.strip())
check(fasta.concat_with_separators(fa, "N" * K) == "".join(parts).encode(), "reference concatenation")
ns = run(snippet("graph/end_multiplicity_labels.py", "_seq = bytearray()", "ref = LUT"), a=types.SimpleNamespace(ref=fa), K=K)
check(bytes(ns["_seq"]) == fasta.concat_with_separators(fa, "N" * K), "end_multiplicity_labels streamed reference")

# ---------------- quast_tsv ----------------
rep = os.path.join(TMP, "report.tsv")
asms = ["greedy", "mlcut_t05", "mlcut_t1", "xfer_rel_t035", "mm_t0.5"]
metr = ["# contigs", "Largest contig", "Total length", "N50", "NGA50", "# misassemblies", "Genome fraction (%)",
        "Duplication ratio", "# mismatches per 100 kbp", "# indels per 100 kbp", "Total aligned length"]
with open(rep, "w") as fh:
    fh.write("Assembly\t" + "\t".join(asms) + "\n")
    for m in metr:
        fh.write(m + "\t" + "\t".join(f"{rng.integers(1, 2_000_000):,}" if m == "Total length" else str(rng.integers(1, 20000))
                                      for _ in asms) + "\n")
ns = run(lines_with("eval/frontier_summary.py", "r = list(csv.reader(open(a.report)", 2), csv=__import__("csv"), a=types.SimpleNamespace(report=rep))
names_, rows_ = quast_tsv.by_metric(rep)
check(names_ == ns["names"] and rows_ == ns["rows"], "frontier_summary parser")
mine = quast_tsv.by_assembly(rep, "v2"); quast_tsv.by_assembly(rep, "b", into=mine)
for _qt in (None, quast_tsv):   # E7: the script's local copy (_qt None) and its common.quast_tsv path
    ns = run(snippet("eval/make_assembly_table.py", "rep = {}", "num = lambda"), csv=__import__("csv"), _qt=_qt,
             a=types.SimpleNamespace(report=[f"v2={rep}", f"b={rep}"]))
    check(mine == ns["rep"], "make_assembly_table parser")
for rel in ("eval/frontier_summary.py", "eval/make_assembly_table.py"):
    ns = run(lines_with(rel, "num = lambda s:", 1))
    vals = [v for r_ in rows_.values() for v in r_.values()]
    check([ns["num"](v) for v in vals] == [quast_tsv.num(v) for v in vals], rel + " num")

# ---------------- metrics ----------------
paths = []
for t in range(2):
    n = 4000
    y = np.where(rng.random(n) < 0.2, -1, (rng.random(n) < 0.7).astype(int))
    fold = np.where(rng.random(n) < 0.1, -1, rng.integers(0, 5, n))
    prob = np.clip(0.35 * (y == 1) + rng.random(n) * 0.75, 0, 1)
    p = os.path.join(TMP, f"m{t}_preds.csv")
    pd.DataFrame({"id": np.arange(n), "prob": prob, "label": y, "fold": fold, "label_src": "x"}).to_csv(p, index=False)
    paths.append(p)
out = os.path.join(TMP, "fm")
env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
for thr in ("0.5", "0.62"):
    subprocess.run([sys.executable, os.path.join(SRC, "models", "full_metrics.py"), "--preds", *paths, "--names", "A", "B",
                    "--thr", thr, "--out", out], check=True, stdout=subprocess.DEVNULL, env=env)
    T = metrics.table(paths, ["A", "B"], float(thr)); mine_csv = os.path.join(TMP, "mine.csv")
    T.round(4).to_csv(mine_csv, index=False)
    check(open(mine_csv, "rb").read() == open(out + "_table.csv", "rb").read(), f"full_metrics table thr {thr}")
ns = run(function("eval/seq_composition_and_breakdown.py", "metrics_at"),
         precision_recall_fscore_support=metrics.precision_recall_fscore_support, matthews_corrcoef=metrics.matthews_corrcoef,
         roc_auc_score=metrics.roc_auc_score)
d = metrics.scored(pd.read_csv(paths[0]))
for thr in (0.3, 0.5, 0.8):
    check(ns["metrics_at"](d.label.values, d.prob.values, thr) == metrics.metrics_at(d.label.values, d.prob.values, thr), "metrics_at")

# ---------------- config (E7): config.yaml / common.config.DEFAULTS against the constants the code actually uses ----------------
import glob, re  # noqa: E402
from common import config  # noqa: E402


def repo_text(rel):
    with open(os.path.join(ROOT, rel)) as fh:
        return fh.read()


def arg_default(rel, flag):
    """Literal default of add_argument(flag, ...) in src/<rel> (parsed with ast, so formatting does not matter)."""
    for node in ast.walk(ast.parse(text(rel))):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == flag):
            for kw in node.keywords:
                if kw.arg == "default":
                    return ast.literal_eval(kw.value)
    raise KeyError(f"{rel}: no default for {flag}")


C = config.DEFAULTS
try:
    import yaml  # noqa: F401
    check(config.load() == C, "config.yaml == common.config.DEFAULTS")
except ImportError:
    print("note: PyYAML missing, config.yaml itself not parsed (DEFAULTS checked against the code only)")
_saved = sys.modules.get("yaml"); sys.modules["yaml"] = None          # simulate a missing PyYAML
try:
    check(config.load() == C and config.load() is not C, "config.load() without PyYAML -> copy of DEFAULTS")
finally:
    if _saved is None: del sys.modules["yaml"]
    else: sys.modules["yaml"] = _saved
check(config.load(os.path.join(TMP, "no_such.yaml")) == C, "config.load() without the file -> DEFAULTS")
# graph
check(C["graph"]["k"] == 31 and "-kmer-size 31" in repo_text("scripts/run_42x_bcalm.sh"), "k = 31 (bcalm)")
for rel in ("graph/label_links.py", "graph/read_support_features.py"):
    check(arg_default(rel, "--k") == C["graph"]["k"], rel + " --k")
check("7x -> 2, 21x -> 3, 42x -> 4" in repo_text("scripts/run_42x_bcalm.sh") and "ABUN=${ABUN:-4}" in repo_text("scripts/run_42x_bcalm.sh")
      and C["graph"]["bcalm_abundance_min"] == {"7x": 2, "21x": 3, "42x": 4}, "bcalm abundance per depth")
_v = repo_text("scripts/run_phase1_validity.sh")
check(f"MIN_COV_42=${{MIN_COV_42:-{C['graph']['label_min_cov']['42x']}}}" in _v and
      f"MIN_COV_21=${{MIN_COV_21:-{C['graph']['label_min_cov']['21x']}}}" in _v, "label min-cov 42x / 21x (run_phase1_validity.sh)")
check(arg_default("graph/build_graph_and_labels.py", "--min-cov") == C["graph"]["label_min_cov"]["21x"], "graph_21x = build default --min-cov")
check(C["paths"]["graphs"]["7x"].endswith("_cov70") and C["graph"]["label_min_cov"]["7x"] == 0.7, "graph_7x_cov70 = --min-cov 0.7")
check(arg_default("graph/build_graph_and_labels.py", "--min-label-len") == C["graph"]["label_min_len"], "min-label-len")
# split
S = C["split"]
check(S["block_size"] == blocks.BLOCK_SIZE and S["n_groups"] == blocks.N_GROUPS, "block size / groups == common.blocks")
for rel in ("graph/build_graph_and_labels.py", "graph/end_multiplicity_labels.py", "graph/label_links.py", "models/block_cv_predictions.py",
            "models/cv_fast.py", "models/gbm_cv_preds.py", "models/transfer_fast.py", "assembly/cut_ml.py"):
    check(arg_default(rel, "--block-size") == S["block_size"], rel + " --block-size")
for rel in ("models/block_cv_predictions.py", "models/cv_fast.py", "models/gbm_cv_preds.py", "models/transfer_fast.py"):
    check(arg_default(rel, "--folds") == S["n_groups"], rel + " --folds")
check(arg_default("assembly/cut_ml.py", "--block-offset") == 0, "cut_ml --block-offset 0")
_rule = eval("lambda pos: " + S["rule"])
check(all(_rule(int(p)) == blocks.block_group(int(p)) for p in pos if p >= 0), "split rule string == blocks.block_group")
check(all(blocks.fixed_split(int(p)) == (2 if _rule(int(p)) == S["fixed_split"]["test_group"] else
                                         1 if _rule(int(p)) == S["fixed_split"]["val_group"] else 0) for p in pos if p >= 0),
      "fixed split test / val groups")
# QUAST: every quast.py call in the drivers uses the flags and (by name or $G) the reference
_q = [l for f in glob.glob(os.path.join(ROOT, "scripts", "*.sh")) + glob.glob(os.path.join(SRC, "*", "*.sh"))
      for l in open(f) if re.search(r"(^|[;{]\s*)quast\.py\s", l.lstrip()) and not l.lstrip().startswith("#")]
check(len(_q) > 10 and all(" ".join(C["quast"]["flags"][:2]) in l and C["quast"]["flags"][2] in l.split() for l in _q), "QUAST flags")
check(all("-r genome.fasta" in l or re.search(r'-r "?\$G"?', l) for l in _q) and C["quast"]["reference"] == "genome.fasta", "QUAST reference")
# corrector
R = C["corrector"]
check(arg_default("assembly/cut_ml.py", "--w") == R["window"] and arg_default("assembly/contig_window_support.py", "--w") == R["window"]
      and arg_default("assembly/contig_window_support.py", "--step") == R["step"], "window 64 / step 16")
check(arg_default("assembly/cut_ml.py", "--cand-max") == R["cand_max"], "cand-max 3")
check(arg_default("assembly/xfer_cut.py", "--thrs") == ",".join(map(str, R["thresholds"]))
      and arg_default("assembly/cut_ml.py", "--xfer-thrs") == ",".join(map(str, R["thresholds"])), "corrector thresholds")
check("--thrs 0.3,0.5,0.7" in repo_text("scripts/run_cut_seeds.sh"), "run_cut_seeds thresholds")
# seeds
check("for S in " + " ".join(map(str, C["seeds"])) + ";" in repo_text("scripts/run_cut_seeds.sh"), "seeds 0-4 (run_cut_seeds.sh)")
for rel in ("assembly/cut_ml.py", "assembly/xfer_cut.py"):
    check('SEED = int(os.environ.get("SEED", "0"))' in text(rel), rel + " SEED default 0")
# depth transfer (reported numbers; the shift itself is computed in transfer_fast.py)
X = C["depth_transfer"]
check(f"+{X['shift']['42x']:.3f} at 42x, {X['shift']['7x']:.3f} at 7x" in repo_text("CLAUDE.md"), "depth shifts == CLAUDE.md")
check(f"--train-graph-dir graph_{X['train']}" in text("models/transfer_fast.py"), "transfer train depth (transfer_fast.py usage)")
# conda envs: the names the drivers activate, and the env files
_acts = set(m for f in glob.glob(os.path.join(ROOT, "scripts", "*.sh")) + glob.glob(os.path.join(SRC, "*", "*.sh"))
            for m in re.findall(r"conda activate (\w+)", open(f).read()))
_ymls = {re.search(r"^name:\s*(\S+)", open(f).read(), re.M).group(1) for f in glob.glob(os.path.join(ROOT, "envs", "*.yml"))}
E_ = C["conda_envs"]
check(_acts <= set(E_.values()) and {E_["gnn"], E_["quast"], E_["mega"], E_["metamic"]} <= _ymls, "conda env names")
check("`base` (bcalm, minimap2)" in repo_text("HANDOFF_NEXT_STEPS.md") and E_["base"] == "base", "base env (docs)")
# default paths: each one appears in the drivers
P = C["paths"]
_drv = "".join(open(f).read() for f in glob.glob(os.path.join(ROOT, "scripts", "*.sh")))
check("WORK=${WORK:-~/work}" in _drv and P["work"] == "~/work", "WORK default")
for v in [P["genome"], P["rmsk"], P["minimap2_preset"], *P["reads_42x"], *P["reads_21x"], *P["unitigs"].values(), *P["graphs"].values(),
          *P["megahit_contigs"].values(), *P["corrector_dirs"].values()]:
    check(v in _drv, "path in drivers: " + v)

# ---------------- E7 migration wiring: the scripts' _common() finds src/common, and falls back to their local copy ----------------
MIGRATED = {"assembly/xfer_cut.py": ["fasta"], "assembly/break_contigs.py": ["fasta"], "assembly/random_cuts.py": ["fasta"],
            "assembly/cut_ml.py": ["fasta", "blocks"], "assembly/contig_window_support.py": ["fasta"], "graph/homology_features.py": ["fasta"],
            "graph/end_multiplicity_labels.py": ["fasta", "blocks"], "graph/node_labels_from_links.py": ["blocks"],
            "graph/build_graph_and_labels.py": ["blocks"], "models/gbm_cv_preds.py": ["blocks"], "eval/frontier_summary.py": ["quast_tsv"],
            "eval/make_assembly_table.py": ["quast_tsv"], "models/full_metrics.py": ["metrics"]}
_mods = {"fasta": fasta, "blocks": blocks, "quast_tsv": quast_tsv, "metrics": metrics}
_lone = os.path.join(TMP, "lone", "assembly"); os.makedirs(_lone)          # a script folder without src/common next to it
for rel, mods in MIGRATED.items():
    for m in mods:
        check(f'_common("{m}")' in text(rel), rel + " uses common." + m)
    path0 = list(sys.path)
    ns = run(function(rel, "_common"), __file__=os.path.join(SRC, rel))
    check(all(ns["_common"](m) is _mods[m] for m in mods), rel + " _common() -> src/common")
    check(sys.path == path0, rel + " _common() restores sys.path")
    ns = run(function(rel, "_common"), __file__=os.path.join(_lone, os.path.basename(rel)))
    check(all(ns["_common"](m) is None for m in mods), rel + " _common() without src/common -> None (local copy)")
    os.environ["DL_NO_COMMON"] = "1"
    ns = run(function(rel, "_common"), __file__=os.path.join(SRC, rel))
    check(all(ns["_common"](m) is None for m in mods), rel + " DL_NO_COMMON=1 -> None")
    del os.environ["DL_NO_COMMON"]

import shutil  # noqa: E402
shutil.rmtree(TMP, ignore_errors=True)
print(f"test_common: all {n_checks} checks passed")
