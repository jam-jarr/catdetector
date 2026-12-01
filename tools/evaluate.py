#!/usr/bin/env python3
"""
Feasibility evaluation: can the HMMD radar tell apart EMPTY / HUMAN / CAT?

Differences from train_baseline.py (which is kept as the quick sanity check):
  * reads every capture, including old files with generic c000..c319 columns
  * evaluates with LEAVE-ONE-RECORDING-OUT cross-validation: each test fold is a
    whole recording file the model never saw (no leakage between overlapping
    windows, every class present in training)
  * compares several feature sets and models
  * answers four questions: 3-class (empty/human/cat), empty vs occupied
    (human + cat merged), empty vs human, cat vs not-cat (empty + human merged)
  * saves plots and a summary for the report/slides in results/

Usage (from the catdetector folder):
    python tools/evaluate.py            # quick: random forest, 2 feature sets (~1-2 min)
    python tools/evaluate.py --full     # all 4 feature sets x 4 models (slow, 10+ min)
    python tools/evaluate.py --captures "tools/captures/*.csv" "tools/captures/prev/*.csv"
"""

import argparse
import csv
import glob
import os
import sys
from collections import Counter

import numpy as np

DOP, RNG = 20, 16
GATE_M = 0.7
LABELS = {1: "empty", 2: "human", 3: "cat"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------- loading
def load_capture(path):
    """Return maps (T, 20 Doppler, 16 gates) as float, labels (T,), epoch_us (T,)."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if len(r) == len(header)]

    idx = {n: i for i, n in enumerate(header)}
    cell_idx = [None] * (DOP * RNG)
    for i, name in enumerate(header):
        if name.startswith("d") and "g" in name:            # d<bin>g<gate>
            b, g = name[1:].split("g")
            cell_idx[int(b) * RNG + int(g)] = i
        elif name.startswith("c") and name[1:].isdigit():   # old files: c000..c319
            c = int(name[1:])                                # same firmware order
            if c < DOP * RNG:
                cell_idx[c] = i
    if any(c is None for c in cell_idx):
        raise ValueError(f"{path}: could not find all 320 RDMAP columns")

    data = np.array([[float(r[i]) for i in cell_idx] for r in rows], dtype=np.float64)
    maps = data.reshape(-1, DOP, RNG)
    labels = np.array([int(r[idx["label"]]) for r in rows])
    t_col = "epoch_us" if "epoch_us" in idx else "ts_us"
    epoch = np.array([int(r[idx[t_col]]) for r in rows], dtype=np.int64)
    return maps, labels, epoch


def segments(epoch, gap_factor=4.0):
    """Contiguous runs (split where frames are missing)."""
    if len(epoch) < 2:
        return [(0, len(epoch))]
    dt = np.diff(epoch)
    period = np.median(dt[dt > 0])
    breaks = np.where(dt > gap_factor * period)[0]
    edges = np.concatenate(([0], breaks + 1, [len(epoch)]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def make_windows(files, window, hop):
    """Cut every file into pure-label windows. Returns list of (W,20,16) arrays,
    labels, and the recording each window came from."""
    W, y, groups = [], [], []
    for name, (maps, labels, epoch) in files.items():
        for a, b in segments(epoch):
            for s in range(a, b - window + 1, hop):
                lab = labels[s:s + window]
                if len(set(lab.tolist())) != 1 or lab[0] not in LABELS:
                    continue
                W.append(maps[s:s + window])
                y.append(int(lab[0]))
                groups.append(name)
    return np.array(W), np.array(y), np.array(groups)


# ----------------------------------------------------------------- features
def feat_cells(W, drop_gates):
    """train_baseline.py features: log1p, then temporal mean + std of every cell."""
    keep = [g for g in range(RNG) if g not in drop_gates]
    L = np.log1p(W[:, :, :, keep])                       # (N, T, 20, G)
    n = L.shape[0]
    return np.concatenate([L.mean(1).reshape(n, -1), L.std(1).reshape(n, -1)], axis=1)


def feat_physics(W, dc):
    """Compact, interpretable features (88):
       - energy per range gate (= height profile seen from the ceiling), mean + std over time
       - MOVING energy per gate (zero-velocity bins dc-1..dc+1 removed)
       - Doppler profile (velocity distribution) from gates 2-15, mean + std over time
    """
    moving = W.copy()
    moving[:, :, max(dc - 1, 0):dc + 2, :] = 0
    g_all = np.log1p(W.sum(axis=2))                      # (N, T, 16)
    g_mov = np.log1p(moving.sum(axis=2))                 # (N, T, 16)
    d_prof = np.log1p(W[:, :, :, 2:].sum(axis=3))        # (N, T, 20)
    return np.concatenate([g_all.mean(1), g_all.std(1), g_mov.mean(1),
                           d_prof.mean(1), d_prof.std(1)], axis=1)


# ----------------------------------------------------------------- models
def make_models():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, C=0.1, class_weight="balanced")),
        "rf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             class_weight="balanced", random_state=0, n_jobs=-1),
        # kept small: with ~600 windows more iterations add run time, not accuracy
        "gboost": lambda: HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1,
                                                         max_leaf_nodes=15,
                                                         class_weight="balanced", random_state=0),
        "svm": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, class_weight="balanced")),
    }


def leave_one_recording_out(make_model, X, y, groups):
    """Pooled predictions where each recording is predicted by a model trained
    on all the other recordings."""
    pred = np.empty_like(y)
    for g in np.unique(groups):
        test = groups == g
        train = ~test
        if len(np.unique(y[train])) < 2:
            pred[test] = Counter(y[train]).most_common(1)[0][0]
            continue
        m = make_model()
        m.fit(X[train], y[train])
        pred[test] = m.predict(X[test])
    return pred


# ----------------------------------------------------------------- plots
def save_plots(W, y, cms, out_dir, dc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. average range-Doppler map per class
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (code, name) in zip(axes, LABELS.items()):
        m = np.log1p(W[y == code]).mean(axis=(0, 1))     # (20, 16)
        im = ax.imshow(m.T, origin="lower", aspect="auto", cmap="viridis",
                       extent=[-0.5, DOP - 0.5, 0, RNG * GATE_M])
        ax.set(title=f"{name} (n={int((y == code).sum())} windows)",
               xlabel="Doppler bin", ylabel="range from sensor (m)")
        fig.colorbar(im, ax=ax, label="log(1+power)")
    fig.suptitle("Average range-Doppler map per class (sensor on ceiling)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "avg_map_per_class.png"), dpi=140)
    plt.close(fig)

    # 2. range profile per class (energy per gate, all Doppler bins)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for code, name in LABELS.items():
        sel = W[y == code]
        prof_all = np.log1p(sel.sum(axis=2)).mean(axis=1)            # (n, 16)
        mov = sel.copy()
        mov[:, :, max(dc - 1, 0):dc + 2, :] = 0
        prof_mov = np.log1p(mov.sum(axis=2)).mean(axis=1)
        r = np.arange(RNG) * GATE_M + GATE_M / 2
        for ax, prof in zip(axes, [prof_all, prof_mov]):
            mu, sd = prof.mean(0), prof.std(0)
            ax.plot(r, mu, marker="o", label=name)
            ax.fill_between(r, mu - sd, mu + sd, alpha=0.15)
    axes[0].set(title="Energy per range gate (all velocities)",
                xlabel="range from sensor (m)", ylabel="log(1+power)")
    axes[1].set(title=f"Moving energy per range gate (bins {dc-1}-{dc+1} removed)",
                xlabel="range from sensor (m)", ylabel="log(1+power)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "range_profile_per_class.png"), dpi=140)
    plt.close(fig)

    # 3. confusion matrices of the best model per task
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, axes = plt.subplots(1, len(cms), figsize=(4.6 * len(cms), 4.2))
    for ax, (title, cm, names) in zip(np.atleast_1d(axes), cms):
        ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Leave-one-recording-out evaluation")
    ap.add_argument("--captures", nargs="+",
                    default=[os.path.join(ROOT, "tools", "captures", "*.csv"),
                             os.path.join(ROOT, "tools", "captures", "prev", "*.csv")])
    ap.add_argument("--window", type=int, default=10, help="frames per window (10 = ~2.1 s)")
    ap.add_argument("--hop", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--full", action="store_true",
                    help="compare all feature sets and models (slow)")
    args = ap.parse_args()

    from sklearn.metrics import (balanced_accuracy_score, classification_report,
                                 confusion_matrix, f1_score)

    paths = sorted({p for pat in args.captures for p in glob.glob(pat)})
    if not paths:
        sys.exit("no capture files found")
    files = {}
    for p in paths:
        name = os.path.relpath(p, os.path.join(ROOT, "tools", "captures"))
        files[name] = load_capture(p)
        maps, labels, epoch = files[name]
        counts = {LABELS.get(k, f"label{k}"): v for k, v in sorted(Counter(labels.tolist()).items())}
        print(f"{name:26s} {len(labels):5d} frames  {(epoch[-1]-epoch[0])/1e6:6.1f} s  {counts}")

    W, y, groups = make_windows(files, args.window, args.hop)
    print(f"\nwindows ({args.window} frames, hop {args.hop}): "
          + ", ".join(f"{LABELS[k]}={v}" for k, v in sorted(Counter(y.tolist()).items()))
          + f"  from {len(np.unique(groups))} recordings")

    # zero-velocity (DC) Doppler bin: strongest bin in EMPTY windows, gates 2-15
    dc = int(np.argmax(W[y == 1][:, :, :, 2:].sum(axis=(0, 1, 3))))
    print(f"zero-velocity Doppler bin (from empty windows): {dc}")

    if args.full:
        feature_sets = {
            "cells, drop gates 0-1 (train_baseline)": feat_cells(W, {0, 1}),
            "cells, drop gate 0 only": feat_cells(W, {0}),
            "cells, all gates": feat_cells(W, set()),
            "physics (88 features)": feat_physics(W, dc),
        }
        models = make_models()
    else:
        feature_sets = {
            "cells, drop gates 0-1 (train_baseline)": feat_cells(W, {0, 1}),
            "physics (88 features)": feat_physics(W, dc),
        }
        models = {"rf": make_models()["rf"]}

    tasks = {
        "3-class (empty/human/cat)": np.ones_like(y, dtype=bool),
        "empty vs occupied (human + cat)": np.ones_like(y, dtype=bool),
        "empty vs human": (y == 1) | (y == 2),
        "cat vs not-cat (empty + human)": np.ones_like(y, dtype=bool),
    }
    names = {1: "empty", 2: "human", 3: "cat", 8: "not-cat", 9: "occupied"}

    lines = []
    best = {}
    for task, mask in tasks.items():
        yt = y[mask].copy()
        if task.startswith("empty vs occupied"):
            yt = np.where(yt == 1, 1, 9)                 # 9 = occupied (human or cat)
        elif task.startswith("cat vs not-cat"):
            yt = np.where(yt == 3, 3, 8)                 # 8 = not-cat (empty or human)
        chance = 1 / len(np.unique(yt))
        header = f"\n=== {task}  (balanced-accuracy chance level = {chance:.2f}) ==="
        print(header)
        lines.append(header)
        for fname, X in feature_sets.items():
            for mname, make in models.items():
                pred = leave_one_recording_out(make, X[mask], yt, groups[mask])
                bacc = balanced_accuracy_score(yt, pred)
                f1 = f1_score(yt, pred, average="macro")
                rec = {names[c]: float(np.mean(pred[yt == c] == c)) for c in np.unique(yt)}
                row = (f"  {fname:40s} {mname:7s} bal.acc {bacc:.3f}  macroF1 {f1:.3f}  recall "
                       + " ".join(f"{k}={v:.2f}" for k, v in rec.items()))
                print(row, flush=True)
                lines.append(row)
                if task not in best or bacc > best[task][0]:
                    best[task] = (bacc, fname, mname, yt, pred)

    # detailed report for the best configuration of each task
    cms = []
    for task, (bacc, fname, mname, yt, pred) in best.items():
        classes = list(np.unique(yt))
        block = (f"\n--- BEST for {task}: {fname} + {mname}  (balanced accuracy {bacc:.3f})\n"
                 + classification_report(yt, pred, labels=classes,
                                         target_names=[names[c] for c in classes], zero_division=0)
                 + "confusion matrix (rows = true, cols = predicted), order = "
                 + ", ".join(names[c] for c in classes) + "\n"
                 + str(confusion_matrix(yt, pred, labels=classes)))
        print(block)
        lines.append(block)
        cms.append((f"{task}\n{mname} | bal.acc {bacc:.2f}",
                    confusion_matrix(yt, pred, labels=classes), [names[c] for c in classes]))

    os.makedirs(args.out, exist_ok=True)
    save_plots(W, y, cms, args.out, dc)
    with open(os.path.join(args.out, "evaluation_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("Leave-one-recording-out evaluation\n" + "\n".join(lines) + "\n")
    print(f"\nsaved: {args.out}/evaluation_summary.txt, avg_map_per_class.png, "
          "range_profile_per_class.png, confusion_matrices.png")


if __name__ == "__main__":
    main()
