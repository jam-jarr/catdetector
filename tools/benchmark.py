#!/usr/bin/env python3
"""
Benchmark matrix for HMMD RDMAP cat detection.

Compares feature families x models x cross-validation schemes, so claims about
"which part matters" are backed by the same held-out windows everywhere.

Feature families (see radar_features.py for the DSP):
    f0  raw RDMAP cells, window mean+std            640 dims   (old baseline)
    f1  cells normalised by coupling gates          640 dims
    f2  cells after MTI clutter cancellation        640 dims
    f3  physics descriptors, window mean+std         32 dims   <-- reduced model
    f4  physics + temporal window statistics         50 dims

Tasks:
    cat_all    cat (3) and human+cat (4)  vs  empty(1)+human(2)+other(5)   [primary]
    cat_empty  cat vs empty
    cat_human  cat vs human

CV:
    loro   leave-one-label-run-out (primary, pairs with run-level bootstrap CI)
    loso   leave-one-session-out (strictest)

Metric is BALANCED accuracy: cat frames are a minority, so plain accuracy is
dominated by the majority class and says almost nothing.

    python3 tools/benchmark.py 'tools/captures/*.csv'
    python3 tools/benchmark.py 'tools/captures/*.csv' --tasks cat_all cat_empty
    python3 tools/benchmark.py 'tools/captures/*.csv' --families f2 f3 --models logreg gbm
"""

import argparse
import glob
import sys

from radar_features import (PHYS_KEYS, clutter_background, flat, frame_features,
                            label_runs, normalise, read_capture, split_sessions,
                            subtract, temporal_features)

TASKS = {
    "cat_all":   ({3, 4}, {1, 2, 5}),
    "cat_empty": ({3, 4}, {1}),
    "cat_human": ({3, 4}, {2}),
}
FAMILIES = ("f0", "f1", "f2", "f3", "f4")


# --------------------------------------------------------------------------- #
# dataset construction
# --------------------------------------------------------------------------- #

def window_vectors(frames_raw, frames_norm, frames_mti, frames_phys, window):
    """Build one feature vector per family for a window of consecutive frames."""
    import numpy as np

    def mean_std(mats):
        a = np.asarray([flat(m) for m in mats], dtype=np.float32)
        return np.concatenate([a.mean(axis=0), a.std(axis=0)])

    out = {}
    out["f0"] = mean_std(frames_raw)
    out["f1"] = mean_std(frames_norm)
    out["f2"] = mean_std(frames_mti)
    out["f3"] = np.asarray(
        [v for k in PHYS_KEYS
         for v in (np.mean([f[k] for f in frames_phys]),
                   np.std([f[k] for f in frames_phys]))], dtype=np.float32)
    tf = temporal_features(frames_phys)
    out["f4"] = np.asarray(list(tf.values()), dtype=np.float32)
    return out


def build(paths, window, hop):
    """Return a flat list of window records."""
    records = []
    for path in paths:
        powers, labels, ts = read_capture(path)
        if not powers:
            continue
        for si, (a, b) in enumerate(split_sessions(ts)):
            seg = powers[a:b]
            seg_labels = labels[a:b]
            bg = clutter_background(seg)
            raw = seg
            norm = [normalise(p) for p in seg]
            mti = [subtract(p, bg) for p in seg]
            phys = [frame_features(p, bg) for p in seg]

            for (rs, re_, lab) in label_runs(seg_labels):
                if lab == 0 or (re_ - rs) < window:
                    continue
                for s in range(rs, re_ - window + 1, hop):
                    e = s + window
                    vectors = window_vectors(raw[s:e], norm[s:e], mti[s:e],
                                             phys[s:e], window)
                    records.append({
                        "vectors": vectors,
                        "label": lab,
                        "run": (path, si, rs),
                        "session": (path, si),
                    })
    return records


def task_labels(records, pos, neg):
    """Filter records to the two classes of a task; returns (kept, y)."""
    kept, y = [], []
    for r in records:
        lab = r["label"]
        if lab in pos:
            kept.append(r)
            y.append(1)
        elif lab in neg:
            kept.append(r)
            y.append(0)
    return kept, y


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

def balanced_accuracy(y, p):
    import numpy as np
    y = np.asarray(y)
    p = np.asarray(p)
    recalls = [float((p[y == c] == c).mean()) for c in (0, 1) if (y == c).any()]
    return float(np.mean(recalls)) if recalls else float("nan")


def make_model(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))
    if kind == "svm":
        return make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", C=3.0, gamma="scale",
                                 class_weight="balanced"))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                      class_weight="balanced_subsample", random_state=0)
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            max_depth=3, max_iter=250, learning_rate=0.06,
            min_samples_leaf=10, l2_regularization=1.0, random_state=0)
    raise SystemExit(f"unknown model {kind}")


def cv_predict(records, y, family, kind, scheme):
    """Fit/predict leaving out whole groups. Returns (y_true, y_pred, groups)."""
    import numpy as np

    key = "run" if scheme == "loro" else "session"
    groups = [r[key] for r in records]
    uniq = sorted(set(groups))

    # Build the matrix once, not once per fold.
    X = np.asarray([r["vectors"][family] for r in records], dtype=np.float32)
    y_all = np.asarray(y)

    y_true, y_pred, y_group = [], [], []
    for g in uniq:
        te = [i for i, gg in enumerate(groups) if gg == g]
        tr = [i for i, gg in enumerate(groups) if gg != g]
        if not te or not tr:
            continue
        if len({y[i] for i in tr}) < 2:
            continue
        clf = make_model(kind)
        clf.fit(X[tr], y_all[tr])
        pred = clf.predict(X[te])
        for i, p in zip(te, pred):
            y_true.append(y[i])
            y_pred.append(int(p))
            y_group.append(g)
    return y_true, y_pred, y_group


def group_codes(groups):
    """Map arbitrary hashable group labels to dense integer codes.

    Needed because numpy silently turns a list of equal-length tuples into a 2-D
    array, and array rows are unhashable -- they cannot key a dict.
    """
    index = {}
    codes = [index.setdefault(g, len(index)) for g in groups]
    return codes, len(index)


def bootstrap_ci(y_true, y_pred, groups, n_boot=2000, seed=0):
    """Resample held-out GROUPS (not rows): windows inside a run are correlated."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    codes, n_groups = group_codes(groups)
    codes = np.asarray(codes)
    idx_by = [np.where(codes == k)[0] for k in range(n_groups)]

    scores = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_groups, size=n_groups)
        rows = np.concatenate([idx_by[k] for k in pick])
        if len(set(y_true[rows].tolist())) < 2:
            continue
        scores.append(balanced_accuracy(y_true[rows], y_pred[rows]))
    if not scores:
        return float("nan"), float("nan")
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Benchmark feature families x models")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--tasks", nargs="+", default=["cat_all"], choices=list(TASKS))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--models", nargs="+", default=["logreg", "gbm", "svm", "rf"])
    ap.add_argument("--cv", default="loro", choices=["loro", "loso"])
    ap.add_argument("--window", type=int, default=10, help="frames per window (~2.1 s)")
    ap.add_argument("--hop", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", help="write results as CSV here")
    args = ap.parse_args()

    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError as exc:
        sys.exit(f"missing dependency: {exc}\n  pip install -r tools/requirements.txt")

    paths = []
    for pat in args.inputs:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    if not paths:
        sys.exit("no input files")

    print(f"building windows from {len(paths)} file(s)...")
    records = build(paths, args.window, args.hop)
    if not records:
        sys.exit("no windows built -- check labels and --window size")
    print(f"{len(records)} windows, {len({r['run'] for r in records})} runs, "
          f"{len({r['session'] for r in records})} sessions")

    rows = []
    for task in args.tasks:
        pos, neg = TASKS[task]
        kept, y = task_labels(records, pos, neg)
        if len(set(y)) < 2:
            print(f"\n{task}: only one class present, skipping")
            continue
        n_pos = sum(y)
        print(f"\n=== task {task} ===  {len(kept)} windows "
              f"(cat={n_pos}, not-cat={len(y) - n_pos}, "
              f"majority={100 * max(n_pos, len(y) - n_pos) / len(y):.0f}%)")
        print(f"  {'family':7s} {'model':8s} {'bal.acc':>8s}  95% CI          "
              f"{'recall cat':>10s} {'recall neg':>10s}")

        for family in args.families:
            for kind in args.models:
                yt, yp, yg = cv_predict(kept, y, family, kind, args.cv)
                if not yt:
                    continue
                acc = balanced_accuracy(yt, yp)
                lo, hi = bootstrap_ci(yt, yp, yg, args.boot)
                import numpy as np
                yt_a, yp_a = np.asarray(yt), np.asarray(yp)
                rc = float((yp_a[yt_a == 1] == 1).mean()) if (yt_a == 1).any() else float("nan")
                rn = float((yp_a[yt_a == 0] == 0).mean()) if (yt_a == 0).any() else float("nan")
                print(f"  {family:7s} {kind:8s} {100 * acc:7.1f}%  "
                      f"[{100 * lo:5.1f}, {100 * hi:5.1f}]  "
                      f"{100 * rc:9.1f}% {100 * rn:9.1f}%")
                rows.append({"task": task, "family": family, "model": kind,
                             "n": len(yt), "bal_acc": acc, "ci_lo": lo, "ci_hi": hi,
                             "recall_cat": rc, "recall_neg": rn})

    if args.out and rows:
        import csv as _csv
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out}")

    print("\nReading the table:")
    print("  - compare rows within a column, not across tasks")
    print("  - overlapping CIs mean 'no difference'; do not order them")
    print("  - if f3 (32 dims) matches f0 (640 dims), the physics features are doing")
    print("    the work and the model can stay small and interpretable")
    print("  - cat_all is the product metric; cat_human is the easy one")


if __name__ == "__main__":
    main()
