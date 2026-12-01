#!/usr/bin/env python3
"""
Baseline classifier for HMMD RDMAP captures.

Purpose: prove (or disprove) that a capture is separable before investing in a
real model. Nothing here is the final classifier -- it is a sanity gate.

Features per time window: temporal mean and std of each cell over the window.

Cross-validation modes (--cv):
    run         leave-one-label-run-out. Each contiguous stretch of a single label
                is held out in turn. This is the honest default: it answers "can
                the model recognise a NEW recording of this activity?", which is
                what you actually need. Random or time splits on overlapping
                windows flatter the result badly.
    time        first N% of frames train, remainder test (chronological).
    stratified  StratifiedKFold over windows. Reported for comparison only --
                adjacent windows overlap, so this leaks and overstates accuracy.

Binary mode (--binary-cat) collapses the problem to cat vs not-cat:
    labels 3 (cat) and 4 (human+cat) -> 1 = "cat"
    labels 1 (empty), 2 (human), 5 (other) -> 0 = "not-cat"
    label  0 (unlabeled) is dropped, as always.
This makes the negatives more numerous and lets the model pool 'empty' and
'human' into one class instead of spending capacity telling them apart. It also
makes accuracy misleading (the classes are unbalanced), so balanced accuracy is
printed alongside it.

Usage:
    python3 tools/train_baseline.py tools/captures/*.csv
    python3 tools/train_baseline.py tools/captures/*.csv --binary-cat
    python3 tools/train_baseline.py cap.csv --cv time --window 6
    python3 tools/train_baseline.py cap.csv --labels labels.csv --model rf
"""

import argparse
import csv
import glob
import hashlib
import os
import sys
from collections import Counter

_IMPORT_ERROR = None
try:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (balanced_accuracy_score, classification_report,
                                 confusion_matrix)
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:          # keep --list-inputs usable without deps
    np = None
    _IMPORT_ERROR = exc


def require_ml_deps():
    if _IMPORT_ERROR is not None:
        sys.exit(f"missing dependency: {_IMPORT_ERROR}\n"
                 f"  pip install -r tools/requirements.txt")

LEGEND = {0: "unlabeled", 1: "empty", 2: "human", 3: "cat", 4: "human+cat", 5: "other"}

# --binary-cat: "is there a cat under the sensor?"
CAT_POSITIVE = (3, 4)          # cat, human+cat
BINARY_LEGEND = {1: "cat", 0: "not-cat"}


# --------------------------------------------------------------------------- #
# dependency-free input inspection
# --------------------------------------------------------------------------- #

def file_digest(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        h.update(fh.read(chunk))
    return h.hexdigest()


def count_cells(header):
    n = sum(1 for x in header
            if (len(x) > 2 and x[0] == "d" and "g" in x)
            or (len(x) == 3 and x[0] == "e" and x[1:].isdigit()))
    if n:
        return n
    # captures attached mid-stream got generic cNNN names
    return sum(1 for x in header if len(x) == 4 and x[0] == "c" and x[1:].isdigit())


def inspect_csv(path):
    """Cheap structural scan -- pure stdlib, so it works before numpy exists."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        ci = {n: i for i, n in enumerate(header)}
        ti = ci.get("ts_us")
        li = ci.get("label")
        rows, labels, back, prev = 0, Counter(), 0, None
        for r in reader:
            if not r or len(r) != len(header):
                continue
            rows += 1
            if li is not None:
                try:
                    labels[int(r[li])] += 1
                except ValueError:
                    pass
            if ti is not None:
                try:
                    t = int(r[ti])
                except ValueError:
                    continue
                if prev is not None and t < prev:
                    back += 1
                prev = t
    return {"path": path, "rows": rows, "cols": len(header),
            "cells": count_cells(header), "labels": labels, "back": back}


def resolve_inputs(patterns, warn=True):
    """Expand globs, drop byte-identical duplicates, and sanity-check compatibility."""
    paths = []
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if not hits:
            print(f"[WARN] no files matched {pat!r}")
        paths.extend(hits or [pat])

    seen, unique = {}, []
    for p in paths:
        if not os.path.exists(p):
            sys.exit(f"no such file: {p}")
        d = file_digest(p)
        if d in seen:
            if warn:
                print(f"[WARN] skipping {p}: byte-identical to {seen[d]}")
            continue
        seen[d] = p
        unique.append(p)

    if not unique:
        sys.exit("no usable input files")

    infos = [inspect_csv(p) for p in unique]
    widths = {i["cells"] for i in infos}
    if len(widths) > 1:
        sys.exit("input files disagree on cell count "
                 f"({sorted(widths)}); they must all be the same sensor mode "
                 "(e.g. do not mix a debug-mode RDMAP capture with a report-mode one)")
    return infos


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def load_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r and len(r) == len(header)]

    idx = {name: i for i, name in enumerate(header)}

    cell_cols = [i for i, n in enumerate(header)
                 if len(n) > 2 and n[0] == "d" and "g" in n]
    if not cell_cols:
        cell_cols = [i for i, n in enumerate(header)
                     if len(n) == 3 and n[0] == "e" and n[1:].isdigit()]
    cell_names = [header[i] for i in cell_cols]

    if not cell_cols:
        # Captures attached mid-stream were written with generic cNNN names before
        # capture.py inferred the layout. Recover (doppler, gate) from the index:
        # the RDMAP is 20 doppler bins x 16 range gates, flattened doppler-major.
        generic = [(i, int(n[1:])) for i, n in enumerate(header)
                   if len(n) == 4 and n[0] == "c" and n[1:].isdigit()]
        if len(generic) == 320:
            cell_cols = [i for i, _ in generic]
            cell_names = [f"d{k // 16}g{k % 16}" for _, k in generic]
        elif len(generic) == 16:
            cell_cols = [i for i, _ in generic]
            cell_names = [f"e{k:02d}" for _, k in generic]

    if not cell_cols:
        raise SystemExit(f"{path}: no RDMAP/gate columns found")

    data = np.array([[float(r[i]) for i in cell_cols] for r in rows], dtype=np.float32)
    ts = np.array([int(r[idx["ts_us"]]) for r in rows], dtype=np.int64)
    epoch = np.array([int(r[idx["epoch_us"]]) for r in rows], dtype=np.int64) \
        if "epoch_us" in idx else ts
    labels = np.array([int(r[idx["label"]]) for r in rows], dtype=np.int32) \
        if "label" in idx else np.zeros(len(rows), dtype=np.int32)

    return header, cell_names, data, epoch, labels


def gate_of(name):
    """Range-gate index for a cell column: 'd3g7' -> 7, 'e07' -> 7, else None."""
    if name.startswith("d") and "g" in name:
        try:
            return int(name.split("g", 1)[1])
        except ValueError:
            return None
    if name.startswith("e") and name[1:].isdigit():
        return int(name[1:])
    return None


def load_label_overrides(path):
    spans = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            spans.append((int(r["start_us"]), int(r["end_us"]), int(r["label"])))
    return spans


def apply_overrides(epoch, labels, spans):
    out = labels.copy()
    for start, end, lbl in spans:
        out[(epoch >= start) & (epoch <= end)] = lbl
    return out


# --------------------------------------------------------------------------- #
# windowing
# --------------------------------------------------------------------------- #

def segment_bounds(epoch, gap_factor=4.0):
    """Split into contiguous runs of frames, breaking on timestamp discontinuities.

    Breaks on BOTH forward gaps (firmware stalls) and backward jumps (the board
    rebooted, or several captured files were concatenated with `cat`, which resets
    the boot-relative timer). Missing the backward case would silently splice two
    unrelated sessions into one segment.
    """
    if len(epoch) < 2:
        return [(0, len(epoch))]
    dt = np.diff(epoch)
    positive = dt[dt > 0]
    period = float(np.median(positive)) if len(positive) else 1.0
    breaks = np.where((dt > gap_factor * period) | (dt < 0))[0]
    edges = np.concatenate(([0], breaks + 1, [len(epoch)]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def label_run_ids(labels, epoch):
    """Unique id per (contiguous time segment, contiguous same-label stretch)."""
    runs = np.full(len(labels), -1, dtype=np.int32)
    rid = 0
    for a, b in segment_bounds(epoch):
        s = a
        while s < b:
            e = s
            while e < b and labels[e] == labels[s]:
                e += 1
            runs[s:e] = rid
            rid += 1
            s = e
    return runs


def build_windows(data, labels, epoch, window, hop):
    """Return (X, y, groups). group = id of the label run the window came from."""
    runs = label_run_ids(labels, epoch)
    segments = segment_bounds(epoch)

    X, y, g = [], [], []
    for a, b in segments:
        for s in range(a, b - window + 1, hop):
            lab = labels[s:s + window]
            if len(set(lab.tolist())) != 1:   # straddles a label change
                continue
            if lab[0] == 0:                   # unlabeled
                continue
            seg = data[s:s + window]
            X.append(np.concatenate([seg.mean(axis=0), seg.std(axis=0)]))
            y.append(int(lab[0]))
            g.append(int(runs[s]))

    if not X:
        return np.empty((0, 0)), np.empty((0,), dtype=int), np.empty((0,), dtype=int)
    return np.vstack(X), np.array(y, dtype=int), np.array(g, dtype=int)


# --------------------------------------------------------------------------- #
# models / evaluation
# --------------------------------------------------------------------------- #

def make_model(kind):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                      class_weight="balanced", random_state=0)
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def fold_report(y_true, y_pred, fold_name, legend=None):
    legend = legend or LEGEND
    names = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    print(f"\n  -- {fold_name} --")
    print("  " + classification_report(
        y_true, y_pred, labels=names,
        target_names=[legend.get(n, str(n)) for n in names],
        zero_division=0).replace("\n", "\n  ").rstrip())
    print("  confusion (rows=true, cols=pred): "
          + ", ".join(legend.get(n, str(n)) for n in names))
    print("  " + str(confusion_matrix(y_true, y_pred, labels=names)).replace("\n", "\n  "))


def cv_run(X, y, groups, kind):
    """Leave-one-label-run-out. The honest test.

    Returns (y_true, y_pred, fold_rows). Each fold holds out one contiguous label
    run, so the model never sees the session that produced the test windows.
    """
    all_true, all_pred, rows = [], [], []
    for g in np.unique(groups):
        test = groups == g
        train = ~test
        if len(set(y[train].tolist())) < 2 or len(y[test]) < 2:
            continue
        clf = make_model(kind)
        clf.fit(X[train], y[train])
        pred = clf.predict(X[test])
        all_true.append(y[test])
        all_pred.append(pred)
        rows.append({
            "n": int(test.sum()),
            "classes": sorted(set(y[test].tolist())),
            "acc": float((pred == y[test]).mean()),
            "unseen": sorted(set(y[test].tolist()) - set(y[train].tolist())),
        })
    if not rows:
        return None, None, []
    return np.concatenate(all_true), np.concatenate(all_pred), rows


def baseline_report(y_true, legend=None):
    """Print the trivial references that any model must beat."""
    legend = legend or LEGEND
    counts = Counter(y_true.tolist())
    total = len(y_true)
    top, top_n = counts.most_common(1)[0]
    print("")
    print("  --- trivial baselines (same held-out windows) ---")
    print(f"  always predict '{legend.get(top, top)}' : "
          f"{top_n}/{total} = {100.0 * top_n / total:.1f}%")
    print(f"  random by class frequency      : "
          f"{100.0 * sum((v / total) ** 2 for v in counts.values()):.1f}%")
    return 100.0 * top_n / total


def cv_time(X, y, split, kind):
    cut = int(len(X) * split)
    if cut < 5 or len(X) - cut < 5:
        return None, None
    clf = make_model(kind)
    clf.fit(X[:cut], y[:cut])
    return y[cut:], clf.predict(X[cut:])


def cv_stratified(X, y, kind):
    counts = np.bincount(y)
    folds = int(min(5, counts[counts > 0].min()))
    if folds < 2:
        return None, None
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    all_true, all_pred = [], []
    for tr, te in skf.split(X, y):
        clf = make_model(kind)
        clf.fit(X[tr], y[tr])
        all_true.append(y[te])
        all_pred.append(clf.predict(X[te]))
    return np.concatenate(all_true), np.concatenate(all_pred)


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Baseline classifier over RDMAP CSV")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--window", type=int, default=10,
                    help="frames per window (default 10; ~2.1 s at 4.73 Hz)")
    ap.add_argument("--hop", type=int, default=5)
    ap.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    ap.add_argument("--cv", choices=["run", "time", "stratified"], default="run")
    ap.add_argument("--split", type=float, default=0.7, help="train fraction for --cv time")
    ap.add_argument("--labels", help="CSV of start_us,end_us,label overrides")
    ap.add_argument("--drop-gates", default="0,1",
                    help="range gates to exclude (default '0,1': antenna coupling)")
    ap.add_argument("--transform", choices=["log1p", "none"], default="log1p")
    ap.add_argument("--list-inputs", action="store_true",
                    help="resolve globs, drop duplicates, report per-file stats, exit")
    ap.add_argument("--binary-cat", action="store_true",
                    help="collapse to two classes: cat (3) and human+cat (4) vs "
                         "empty/human/other. Drops unlabeled (0).")
    args = ap.parse_args()

    infos = resolve_inputs(args.inputs)

    if args.list_inputs:
        print(f"{len(infos)} input file(s) after de-duplication:\n")
        print(f"  {'file':44s} {'rows':>6s} {'cells':>6s}  labels")
        totals = Counter()
        for i in infos:
            labs = ", ".join(f"{LEGEND.get(k, k)}={v}" for k, v in sorted(i["labels"].items()))
            print(f"  {i['path']:44s} {i['rows']:6d} {i['cells']:6d}  {labs}")
            totals.update(i["labels"])
            if i["back"]:
                print(f"    [WARN] {i['back']} backward timestamp jump(s) -- file "
                      f"concatenates multiple sessions; split it into separate files")
        print(f"  {'TOTAL':44s} {sum(i['rows'] for i in infos):6d}")
        print("\n  combined labels: " + ", ".join(
            f"{LEGEND.get(k, k)}={v}" for k, v in sorted(totals.items())))
        return

    require_ml_deps()

    paths = [i["path"] for i in infos]
    drop_gates = {int(x) for x in args.drop_gates.split(",") if x.strip().isdigit()}
    overrides = load_label_overrides(args.labels) if args.labels else None

    Xs, ys, gs = [], [], []
    offset = 0
    for p in paths:
        header, cell_names, data, epoch, labels = load_csv(p)
        if overrides:
            labels = apply_overrides(epoch, labels, overrides)

        if drop_gates:
            keep = [i for i, n in enumerate(cell_names) if gate_of(n) not in drop_gates]
            data = data[:, keep]
        if args.transform == "log1p":
            data = np.log1p(np.maximum(data, 0.0))

        period = float(np.median(np.diff(epoch))) if len(epoch) > 1 else 0.0
        X, y, g = build_windows(data, labels, epoch, args.window, args.hop)

        print(f"{p}: {len(data)} frames, {data.shape[1]} cells, {len(X)} windows")
        if period > 0:
            print(f"    frame period {period/1000:.1f} ms ({1e6/period:.2f} Hz) -> "
                  f"window {args.window} = {args.window*period/1e6:.2f}s")
        counts = Counter(labels[labels != 0].tolist())
        print("    labelled frames: " + (", ".join(
            f"{LEGEND.get(k, k)}={v}" for k, v in sorted(counts.items())) or "none"))

        if len(X):
            Xs.append(X)
            ys.append(y)
            gs.append(g + offset)
            offset += int(g.max()) + 1 if len(g) else 0

    if not Xs:
        sys.exit("\nno labelled windows found. Label frames with c/h/n while capturing.")

    widths = {X.shape[1] for X in Xs}
    if len(widths) > 1:
        sys.exit(f"inconsistent feature widths across files: {sorted(widths)}")

    X = np.vstack(Xs)
    y = np.concatenate(ys)
    groups = np.concatenate(gs)

    legend = LEGEND
    if args.binary_cat:
        # Groups were built from the ORIGINAL labels, so a 'human' run and an
        # adjacent 'human+cat' run stay separate folds. Only the targets change.
        raw_counts = Counter(y.tolist())
        y = np.isin(y, CAT_POSITIVE).astype(int)
        legend = BINARY_LEGEND
        print()
        print("binary mode (--binary-cat): label 3 + 4 -> 'cat', 1/2/5 -> 'not-cat'")
        print("  collapsed from: " + ", ".join(
            f"{LEGEND.get(k, k)}={v}" for k, v in sorted(raw_counts.items())))

    print()
    print("class balance: " + ", ".join(
        f"{legend.get(k, k)}={v}" for k, v in sorted(Counter(y.tolist()).items())))
    print(f"feature matrix: {X.shape}  ({args.transform} transform, "
          f"gates dropped: {sorted(drop_gates) or 'none'})")

    if len(set(y.tolist())) < 2:
        if args.binary_cat:
            sys.exit("\nbinary mode produced only one class -- need both cat (3/4) "
                     "and non-cat (1/2/5) frames.")
        sys.exit("\nneed at least two classes. Record e.g. 'n' (empty) and 'c' (cat).")

    print("")
    print(f"=== cross-validation: {args.cv} ===")
    if args.cv == "run":
        yt, yp, fold_rows = cv_run(X, y, groups, args.model)
        if yt is None:
            sys.exit("not enough distinct label runs to cross-validate; "
                     "record more separate sessions per class")
        print(f"  {len(fold_rows)} folds, {len(yt)} held-out windows")
        print(f"  {'run':>4s} {'n':>4s} {'classes':22s} {'acc':>6s}  note")
        for i2, f in enumerate(fold_rows):
            cls = ",".join(legend.get(c, str(c)) for c in f["classes"])
            note = f"unseen in train: {f['unseen']}" if f["unseen"] else ""
            print(f"  {i2:4d} {f['n']:4d} {cls:22s} {100 * f['acc']:5.0f}%  {note}")
    elif args.cv == "time":
        yt, yp = cv_time(X, y, args.split, args.model)
        if yt is None:
            sys.exit("too few windows for a time split")
        if len(set(yt.tolist())) < 2:
            print("  [WARN] the held-out period contains only one class -- this split "
                  "cannot separate anything. Use --cv run.")
    else:
        yt, yp = cv_stratified(X, y, args.model)
        if yt is None:
            sys.exit("too few windows for stratified CV")
        print("  [WARN] stratified splits leak across overlapping windows; "
              "treat this number as an upper bound only")

    fold_report(yt, yp, f"{args.cv} CV", legend=legend)
    acc = 100.0 * (yt == yp).mean()
    maj = baseline_report(yt, legend=legend)
    bal = 100.0 * balanced_accuracy_score(yt, yp) if len(set(yt.tolist())) > 1 else float("nan")
    print(f"  model accuracy   : {acc:.1f}%")
    print(f"  balanced accuracy: {bal:.1f}%   (macro-averaged recall; trust this "
          f"one when the classes are unbalanced)")
    if acc < maj - 1.0:
        print(f"  [FAIL] WORSE than always predicting the majority class "
              f"({acc:.1f}% < {maj:.1f}%).")
        print("         The features carry no usable class information here. More model")
        print("         capacity will not help -- the data has to change, not the model.")
    elif acc < maj + 5.0:
        print(f"  [WARN] barely above the majority baseline ({acc:.1f}% vs {maj:.1f}%).")
    else:
        print(f"  [PASS] beats the majority baseline by {acc - maj:.1f} points.")
    print("")
    print("A useful rule: compare against --cv run. If stratified looks great and run")
    print("looks like chance, the model memorised the session, not the class.")


if __name__ == "__main__":
    main()
