"""
Train and evaluate a cat / human / empty classifier from Debug-mode
range-Doppler maps recorded with debug_capture.py.

Input:  data/debug/<label>_<anything>_NN.npy   (+ .json with the duration)
        label = first word of the file name: human, cat, empty, both
        e.g. human_walk_01.npy, cat_sit_03.npy, empty_01.npy

Pipeline:
  1. Background (clutter) removal: subtract the average map of the EMPTY
     recordings, so only things that are not static furniture/walls remain.
  2. Cut every recording into ~1 s windows (50 % overlap).
  3. Features per window (signal processing):
       - range: peak gate, centroid, spread, approach speed
       - RCS proxy: peak energy corrected for distance (radar equation, ~R^4)
       - Doppler: mean speed, signed speed, Doppler spread (micro-Doppler)
       - temporal: energy fluctuation
  4. Compare 3 models with leave-recordings-out cross-validation
     (a recording is never in train and test at the same time):
       A. Baseline: thresholds on the RCS proxy only
       B. Random Forest on the hand-crafted features
       C. Random Forest on the raw (dB) range-Doppler map
  5. Save results (confusion matrices, plots, trained model) in results/

Usage (from the project folder):
    python python/train_classifier.py
    python python/train_classifier.py --window 1.0 --data-dir data/debug
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GATE_M = 0.7
KNOWN_LABELS = ["empty", "cat", "human", "both"]
DEFAULT_FPS = 8.0            # used only if a recording has no .json duration


def db(x):
    return 10 * np.log10(np.maximum(x, 0) + 1)


# ---------------------------------------------------------------- loading
def load_recordings(data_dir: Path):
    recs = []
    for npy in sorted(data_dir.glob("*.npy")):
        label = npy.stem.split("_")[0].lower()
        if label not in KNOWN_LABELS:
            print(f"  skipping {npy.name}: name must start with one of {KNOWN_LABELS}")
            continue
        maps = np.load(npy).astype(np.float64)          # (frames, Doppler, gates)
        if maps.ndim != 3 or maps.shape[0] < 2:
            print(f"  skipping {npy.name}: unexpected shape {maps.shape}")
            continue
        fps = DEFAULT_FPS
        meta = npy.with_suffix(".json")
        if meta.exists():
            dur = json.loads(meta.read_text()).get("duration_s")
            if dur:
                fps = maps.shape[0] / dur
        recs.append({"name": npy.stem, "label": label, "maps": maps, "fps": fps})
    return recs


def find_zero_doppler_bin(recs):
    """Static objects (walls, furniture) sit in the zero-velocity bin, which is the
    strongest Doppler bin in empty recordings (or overall, if there are none)."""
    src = [r for r in recs if r["label"] == "empty"] or recs
    profile = sum(np.median(r["maps"], axis=0).sum(axis=1) for r in src)
    return int(np.argmax(profile))


def background_map(recs):
    empties = [r["maps"] for r in recs if r["label"] == "empty"]
    if not empties:
        return None
    return np.median(np.concatenate(empties), axis=0)    # (Doppler, gates)


# ---------------------------------------------------------------- features
FEATURE_NAMES = [
    "moving_energy_db", "peak_gate", "range_centroid_m", "range_spread_gates",
    "active_gates", "rcs_proxy_db", "approach_speed_mps", "doppler_speed_bins",
    "doppler_signed_bins", "doppler_spread_bins", "doppler_spread_std",
    "energy_fluctuation_db",
]


def window_features(w, zero_bin, fps):
    """w: cleaned maps for one window, shape (W, Doppler, gates)."""
    W, D, G = w.shape
    gates = np.arange(G)
    signed = np.arange(D) - zero_bin
    speed = np.abs(signed)

    moving = w.copy()
    moving[:, zero_bin, :] = 0                       # drop zero-velocity (static) energy
    rp = moving.sum(axis=1)                          # (W, G) range profile per frame
    dp = moving.sum(axis=2)                          # (W, D) Doppler profile per frame
    total = rp.sum(axis=1)                           # (W,)

    mean_rp, mean_dp = rp.mean(axis=0), dp.mean(axis=0)
    Er, Ed = mean_rp.sum() + 1e-9, mean_dp.sum() + 1e-9

    centroid = (mean_rp * gates).sum() / Er
    range_spread = np.sqrt((mean_rp * (gates - centroid) ** 2).sum() / Er)
    peak_gate = int(mean_rp.argmax())
    peak_db = db(mean_rp.max())
    active = int((db(mean_rp) > peak_db - 10).sum())

    R = max((centroid + 0.5) * GATE_M, 0.35)         # gate centre in metres
    rcs_proxy = peak_db + 40 * np.log10(R)           # radar equation: P ~ RCS / R^4

    frame_centroids = (rp * gates).sum(axis=1) / (rp.sum(axis=1) + 1e-9) * GATE_M
    t = np.arange(W) / fps
    approach = -np.polyfit(t, frame_centroids, 1)[0] if W > 1 else 0.0

    d_speed = (mean_dp * speed).sum() / Ed
    d_signed = (mean_dp * signed).sum() / Ed
    d_spread = np.sqrt((mean_dp * (speed - d_speed) ** 2).sum() / Ed)
    per_frame_spread = [
        np.sqrt((f * (speed - (f * speed).sum() / (f.sum() + 1e-9)) ** 2).sum() / (f.sum() + 1e-9))
        for f in dp
    ]

    return [
        db(mean_rp.sum()), peak_gate, centroid * GATE_M + GATE_M / 2, range_spread,
        active, rcs_proxy, approach, d_speed, d_signed, d_spread,
        float(np.std(per_frame_spread)), float(np.std(db(total))),
    ]


def build_dataset(recs, zero_bin, bg, window_s):
    X_feat, X_raw, y, groups = [], [], [], []
    for r in recs:
        maps = r["maps"]
        base = bg if bg is not None else np.percentile(maps, 20, axis=0)
        clean = np.clip(maps - base, 0, None)
        win = max(2, int(round(window_s * r["fps"])))
        step = max(1, win // 2)
        n = 0
        for s in range(0, clean.shape[0] - win + 1, step):
            w = clean[s:s + win]
            X_feat.append(window_features(w, zero_bin, r["fps"]))
            X_raw.append(db(w.mean(axis=0)).ravel())
            y.append(r["label"])
            groups.append(r["name"])
            n += 1
        if n == 0:
            print(f"  {r['name']}: too short for one {window_s:.1f} s window - skipped")
    return np.array(X_feat), np.array(X_raw), np.array(y), np.array(groups)


# ---------------------------------------------------------------- plots
def plot_class_maps(recs, bg, out):
    import matplotlib.pyplot as plt
    labels = [l for l in KNOWN_LABELS if any(r["label"] == l for r in recs)]
    fig, axes = plt.subplots(1, len(labels), figsize=(4.5 * len(labels), 4), squeeze=False)
    for ax, label in zip(axes[0], labels):
        maps = np.concatenate([r["maps"] for r in recs if r["label"] == label])
        clean = np.clip(maps - (bg if bg is not None else 0), 0, None)
        im = ax.imshow(db(clean.mean(axis=0)).T, origin="lower", aspect="auto", cmap="viridis",
                       extent=[-0.5, maps.shape[1] - 0.5, 0, maps.shape[2] * GATE_M])
        ax.set(title=f"{label} (avg, background removed)", xlabel="Doppler bin", ylabel="range (m)")
        fig.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_confusion(cm, labels, title, out):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_importance(model, out):
    import matplotlib.pyplot as plt
    imp = model.feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(np.array(FEATURE_NAMES)[order], imp[order], color="#4C72B0")
    ax.set(title="Random Forest feature importance", xlabel="importance")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Train cat/human/empty classifier on Debug-mode maps")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "debug"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--window", type=float, default=1.0, help="window length in seconds (default 1.0)")
    args = ap.parse_args()

    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                     classification_report, confusion_matrix)
        from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        sys.exit("scikit-learn is not installed. Run:  pip install scikit-learn pandas")

    data_dir, results = Path(args.data_dir), Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)

    print(f"Loading recordings from {data_dir}")
    recs = load_recordings(data_dir)
    if not recs:
        sys.exit("No .npy recordings found. Record with debug_capture.py first.")
    per_class = Counter(r["label"] for r in recs)
    print(f"Recordings per class: {dict(per_class)}")

    zero_bin = find_zero_doppler_bin(recs)
    bg = background_map(recs)
    print(f"Zero-velocity Doppler bin: {zero_bin}")
    print("Background removal: " + ("average of empty recordings" if bg is not None
                                    else "no empty recordings -> per-recording 20th percentile"))

    X_feat, X_raw, y, groups = build_dataset(recs, zero_bin, bg, args.window)
    labels = [l for l in KNOWN_LABELS if l in set(y)]
    print(f"Windows per class: {dict(Counter(y))}  (total {len(y)})")

    plot_class_maps(recs, bg, results / "class_average_maps.png")

    try:
        import pandas as pd
        df = pd.DataFrame(X_feat, columns=FEATURE_NAMES)
        df.insert(0, "recording", groups)
        df.insert(0, "label", y)
        df.to_csv(results / "window_features.csv", index=False)
    except ImportError:
        pass

    if len(labels) < 2:
        sys.exit("Need at least 2 classes (e.g. human and empty) to train a classifier.")
    min_recs = min(per_class[l] for l in labels)
    if min_recs < 2:
        sys.exit("Each class needs at least 2 recordings so that one can be used for testing "
                 f"while training on the others. Current: {dict(per_class)}")
    n_splits = min(5, min_recs)

    rcs_col = [FEATURE_NAMES.index("rcs_proxy_db"), FEATURE_NAMES.index("moving_energy_db")]
    models = {
        "A_baseline_rcs_threshold": (DecisionTreeClassifier(max_depth=2, class_weight="balanced",
                                                            random_state=0), X_feat[:, rcs_col]),
        "B_rf_features": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                 random_state=0), X_feat),
        "C_rf_raw_map": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=0), X_raw),
    }

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    lines = [f"Recordings per class: {dict(per_class)}",
             f"Windows per class: {dict(Counter(y))}",
             f"Window: {args.window} s, cross-validation: {n_splits}-fold, split by recording",
             f"Zero-velocity Doppler bin: {zero_bin}", ""]

    for name, (model, X) in models.items():
        pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
        acc = accuracy_score(y, pred)
        bacc = balanced_accuracy_score(y, pred)
        cm = confusion_matrix(y, pred, labels=labels)
        report = classification_report(y, pred, labels=labels, zero_division=0)
        block = f"=== {name} ===\naccuracy {acc:.3f}   balanced accuracy {bacc:.3f}\n{report}"
        print("\n" + block)
        lines.append(block)
        plot_confusion(cm, labels, f"{name}\nbalanced acc {bacc:.2f}", results / f"confusion_{name}.png")

    # Final model on all data (for the live demo later)
    final = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)
    final.fit(X_feat, y)
    plot_importance(final, results / "feature_importance.png")
    joblib.dump({"model": final, "features": FEATURE_NAMES, "zero_bin": zero_bin,
                 "background": bg, "window_s": args.window}, results / "model.joblib")

    (results / "summary.txt").write_text("\n".join(lines))
    print(f"\nSaved results to {results}:")
    for p in sorted(results.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
