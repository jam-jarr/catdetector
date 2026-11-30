#!/usr/bin/env python3
"""
Baseline classifier for HMMD RDMAP captures.

Purpose: prove (or disprove) that a capture contains separable structure before
you invest in a real model. Nothing here is meant to be the final classifier --
it is a sanity gate.

Features per time window:
    per (Doppler bin, range gate) cell -> temporal mean and temporal std
    => 2 * 20 * 16 = 640 features for a 1 s window at ~9 Hz

Labels come from the firmware's live `label` column, or from an external CSV
(--labels) of `start_us,end_us,label` rows that overrides it for offline
annotation by timestamp.

Usage:
    python3 train_baseline.py captures/cat_session.csv
    python3 train_baseline.py captures/*.csv --window 10 --model rf
    python3 train_baseline.py captures/a.csv --labels labels.csv
"""

import argparse
import csv
import glob
import sys
from collections import Counter

import numpy as np

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError:
    sys.exit("scikit-learn is required:  pip install numpy scikit-learn")

LEGEND = {0: "unlabeled", 1: "empty", 2: "human", 3: "cat", 4: "human+cat", 5: "other"}


# --------------------------------------------------------------------------- #

def load_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r]

    idx = {name: i for i, name in enumerate(header)}

    cell_cols = [i for i, n in enumerate(header)
                 if len(n) > 2 and n[0] == "d" and "g" in n]
    if not cell_cols:
        # report mode: e00..e15
        cell_cols = [i for i, n in enumerate(header)
                     if len(n) == 3 and n[0] == "e" and n[1:].isdigit()]
    if not cell_cols:
        raise SystemExit(f"{path}: no RDMAP/gate columns found; header={header[:8]}")

    data = np.array([[float(r[i]) for i in cell_cols] for r in rows], dtype=np.float32)
    ts = np.array([int(r[idx["ts_us"]]) for r in rows], dtype=np.int64)
    epoch = np.array([int(r[idx["epoch_us"]]) for r in rows], dtype=np.int64) \
        if "epoch_us" in idx else ts
    labels = np.array([int(r[idx["label"]]) for r in rows], dtype=np.int32)
    return header, cell_cols, [header[i] for i in cell_cols], data, ts, epoch, labels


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


def segment_bounds(epoch, gap_factor=4.0):
    """Split into contiguous runs; returns list of (start, stop) row indices."""
    if len(epoch) < 2:
        return [(0, len(epoch))]
    dt = np.diff(epoch)
    period = np.median(dt[dt > 0]) if np.any(dt > 0) else 1
    breaks = np.where(dt > gap_factor * period)[0]
    edges = np.concatenate(([0], breaks + 1, [len(epoch)]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def build_windows(data, labels, epoch, window, hop, pure_only=True):
    X, y = [], []
    for a, b in segment_bounds(epoch):
        n = b - a
        for s in range(a, b - window + 1, hop):
            seg = data[s:s + window]
            lab = labels[s:s + window]
            if pure_only and len(set(lab.tolist())) != 1:
                continue
            if lab[0] == 0:          # unlabeled
                continue
            feats = np.concatenate([seg.mean(axis=0), seg.std(axis=0)])
            X.append(feats)
            y.append(int(lab[0]))
    if not X:
        return np.empty((0, 0)), np.empty((0,), dtype=int)
    return np.vstack(X), np.array(y, dtype=int)


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Baseline cat/human classifier over RDMAP CSV")
    ap.add_argument("inputs", nargs="+", help="CSV file(s) or glob(s)")
    ap.add_argument("--window", type=int, default=10, help="frames per window (default 10; ~2.1 s at the measured 4.73 Hz)")
    ap.add_argument("--hop", type=int, default=5, help="window hop in frames (default 5)")
    ap.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    ap.add_argument("--split", type=float, default=0.7, help="fraction used for training")
    ap.add_argument("--labels", help="CSV of start_us,end_us,label overrides")
    ap.add_argument("--drop-gates", default="0,1",
                    help="range gates to exclude, comma separated (default '0,1': "
                         "near-field antenna coupling, ~72%% of all energy). Use '' to keep all.")
    ap.add_argument("--transform", choices=["log1p", "none"], default="log1p",
                    help="cell value transform before windowing (default log1p: "
                         "counts span 0..30000, so compresses the tail)")
    args = ap.parse_args()

    drop_gates = {int(x) for x in args.drop_gates.split(",") if x.strip().isdigit()}

    paths = []
    for pat in args.inputs:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    if not paths:
        sys.exit("no input files matched")

    overrides = load_label_overrides(args.labels) if args.labels else None

    Xs, ys = [], []
    for p in paths:
        header, cell_cols, cell_names, data, ts, epoch, labels = load_csv(p)
        if overrides:
            labels = apply_overrides(epoch, labels, overrides)

        if drop_gates:
            keep = [i for i, n in enumerate(cell_names)
                    if gate_of(n) not in drop_gates]
            data = data[:, keep]

        if args.transform == "log1p":
            data = np.log1p(np.maximum(data, 0.0))

        period_us = float(np.median(np.diff(epoch))) if len(epoch) > 1 else 0.0
        X, y = build_windows(data, labels, epoch, args.window, args.hop)
        print(f"{p}: {len(data)} frames, {data.shape[1]} cells, "
              f"{len(X)} windows, span {(epoch[-1]-epoch[0])/1e6:.1f}s")
        if period_us > 0:
            print(f"    frame period {period_us/1000:.1f} ms ({1e6/period_us:.2f} Hz)"
                  f" -> window {args.window} = {args.window*period_us/1e6:.2f}s, "
                  f"hop {args.hop} = {args.hop*period_us/1e6:.2f}s")
        if len(X):
            Xs.append(X)
            ys.append(y)

    if not Xs:
        sys.exit("no labelled windows found. Did you label frames with c/h/n while recording?")

    X = np.vstack(Xs)
    y = np.concatenate(ys)

    print()
    print("class balance: " + ", ".join(
        f"{LEGEND.get(k, k)}={v}" for k, v in sorted(Counter(y.tolist()).items())))
    print(f"feature matrix: {X.shape}")

    if len(set(y.tolist())) < 2:
        sys.exit("need at least two classes to train. Record some 'n' and some 'c'/'h'.")

    # Time-ordered split (not random) so we do not leak adjacent windows
    # across the train/test boundary.
    cut = int(len(X) * args.split)
    if cut < 10 or len(X) - cut < 10:
        sys.exit(f"too few windows for a {args.split:.0%} split ({len(X)} total)")
    Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]

    if args.model == "rf":
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                     class_weight="balanced", random_state=0)
    else:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, class_weight="balanced"))

    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    names = sorted(set(y.tolist()))
    print()
    print(f"train {len(Xtr)}  test {len(Xte)}")
    print(classification_report(yte, pred, labels=names,
                                target_names=[LEGEND.get(n, str(n)) for n in names],
                                zero_division=0))
    print("confusion matrix (rows=true, cols=pred), order = "
          + ", ".join(LEGEND.get(n, str(n)) for n in names))
    print(confusion_matrix(yte, pred, labels=names))

    print()
    print("NOTE: a time-ordered split answers 'does this generalise forward in time',")
    print("      which is the question that matters. A random split will look better")
    print("      and will be lying to you because adjacent windows overlap.")


if __name__ == "__main__":
    main()
