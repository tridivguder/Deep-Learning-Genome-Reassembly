"""blocks.py -- the genomic-block split rule and the 5-fold block-CV assignment.

Rule (build_graph_and_labels.py, end_multiplicity_labels.py, node_labels_from_links.py, block_cv_predictions.py, cv_fast.py,
gbm_cv_preds.py, cut_ml.py):
  block group  b = ((ref_pos + offset) // block_size) % 5        (offset 0 everywhere except cut_ml.py --block-offset)
  fixed split  test (2) = group 4, val (1) = group 3, train (0) = groups 0-2; -1 for unlabelled nodes
  block CV     fold f: test = group f, val = group (f-1) % folds (early stopping only), train = the rest
Works on numpy arrays and on Python ints.
"""
import numpy as np

BLOCK_SIZE = 5_000_000
N_GROUPS = 5


def _is_int(x):
    return isinstance(x, (int, np.integer))


def block_group(pos, block_size=BLOCK_SIZE, n_groups=N_GROUPS, offset=0):
    """((pos + offset) // block_size) % n_groups  (cut_ml.py: group[ci] = ((best[3] + a.block_offset) // a.block_size) % 5)."""
    if _is_int(pos):
        return ((pos + offset) // block_size) % n_groups
    return ((np.asarray(pos) + offset) // block_size) % n_groups


def fixed_split(pos, label=None, block_size=BLOCK_SIZE):
    """Fixed train/val/test split: 2 if group 4, 1 if group 3, else 0; -1 where label < 0 (when label is given).
    Same as end_multiplicity_labels.py / node_labels_from_links.py
      split = np.where(new >= 0, np.where(blk == 4, 2, np.where(blk == 3, 1, 0)), -1)
    and build_graph_and_labels.py (split = 2 if b == 4 else (1 if b == 3 else 0) for labelled nodes, else -1)."""
    if _is_int(pos) and (label is None or _is_int(label)):
        if label is not None and label < 0:
            return -1
        b = (pos // block_size) % 5
        return 2 if b == 4 else (1 if b == 3 else 0)
    blk = (np.asarray(pos) // block_size) % 5
    s = np.where(blk == 4, 2, np.where(blk == 3, 1, 0))
    return s if label is None else np.where(np.asarray(label) >= 0, s, -1)


def cv_fold(pos, block_size=BLOCK_SIZE, folds=N_GROUPS):
    """Block-CV group of each node, -1 without a position (block_cv_predictions.py / cv_fast.py:
    fold = np.where(pos >= 0, (pos // block_size) % folds, -1)); pos is cast to int64 as there."""
    pos = np.asarray(pos).astype(np.int64)
    return np.where(pos >= 0, (pos // block_size) % folds, -1)


def cv_split(fold, ok, f, folds=N_GROUPS):
    """Split vector of CV fold f (block_cv_predictions.py / cv_fast.py): 2 = test (group f), 1 = val (group (f-1) % folds),
    0 = train (other groups), -1 = not used (ok False). ok = labelled nodes with a position."""
    fold = np.asarray(fold); ok = np.asarray(ok, bool)
    v = (f - 1) % folds
    split = np.full(len(fold), -1, dtype=np.int64)
    split[ok & (fold == f)] = 2
    split[ok & (fold == v)] = 1
    split[ok & (fold != f) & (fold != v)] = 0
    return split


def heldout_prob(prob_fold, fold):
    """Final probability per node (block_cv_predictions.py / cv_fast.py): the fold model that never saw the node's block; the
    mean over the fold models for nodes without a position. prob_fold: (folds, n) array."""
    fold = np.asarray(fold)
    final = prob_fold.mean(axis=0)
    has = fold >= 0
    final[has] = prob_fold[fold[has], np.where(has)[0]]
    return final
