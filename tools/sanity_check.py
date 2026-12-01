#!/usr/bin/env python3
"""
Sanity-check a HMMD RDMAP capture before spending time on modelling.

Answers, in order:
  1. Is the file structurally sound? (rows, timing, dropped frames, duplicates)
  2. Do the values look like radar data? (dynamic range, noise floor)
  3. Does the range profile look like a radar in a room? (leakage + targets)
  4. Is there a Doppler (velocity) axis at all?
  5. Do the frames vary smoothly in time, or is it noise?
  6. Do the labels actually separate? (per-gate effect sizes, with a permutation control)
  7. Can a trivial classifier beat chance? (with a shuffled-label control as the null)

The numeric report uses ONLY the standard library, so it always runs.
Plots need matplotlib; the classifier needs scikit-learn. Both are optional.

    python3 tools/sanity_check.py captures/cat_session.csv
    python3 tools/sanity_check.py captures/*.csv --plot out.png
    python3 tools/sanity_check.py captures/x.csv --no-ascii
"""

import argparse
import csv
import glob
import hashlib
import math
import os
import random
import statistics as st
import sys

RAMP = " .:-=+*#%@"


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def file_digest(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        h.update(fh.read(chunk))
    return h.hexdigest()


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r and len(r) == len(header)]

    idx = {name: i for i, name in enumerate(header)}

    cells = []          # (column_index, doppler, gate)
    for i, name in enumerate(header):
        if len(name) > 2 and name[0] == "d" and "g" in name:
            d, g = name[1:].split("g", 1)
            try:
                cells.append((i, int(d), int(g)))
            except ValueError:
                pass
        elif len(name) == 3 and name[0] == "e" and name[1:].isdigit():
            cells.append((i, None, int(name[1:])))

    if not cells:
        # Captures attached mid-stream were written with generic cNNN names.
        # Recover (doppler, gate) from the flat index: 20 doppler x 16 gates.
        generic = [(i, int(n[1:])) for i, n in enumerate(header)
                   if len(n) == 4 and n[0] == "c" and n[1:].isdigit()]
        if len(generic) == 320:
            cells = [(i, k // 16, k % 16) for i, k in generic]
        elif len(generic) == 16:
            cells = [(i, None, k) for i, k in generic]

    if not cells:
        raise SystemExit(f"{path}: no RDMAP/gate columns found")

    has_doppler = cells[0][1] is not None
    dop_idx = sorted({c[1] for c in cells}) if has_doppler else []
    gate_idx = sorted({c[2] for c in cells})

    ws = max(len(dop_idx), 1)
    hs = len(gate_idx)

    # matrix[row][gate][doppler] laid out as [row][flat]; keep both for convenience
    grid = []
    for r in rows:
        g = [[0.0] * ws for _ in range(hs)]
        for ci, d, gate in cells:
            try:
                g[gate][d if has_doppler else 0] = float(r[ci])
            except ValueError:
                pass
        grid.append(g)

    ts = [int(r[idx["ts_us"]]) for r in rows]
    epoch = [int(r[idx["epoch_us"]]) for r in rows] if "epoch_us" in idx else ts
    labels = [int(r[idx["label"]]) for r in rows] if "label" in idx else [0] * len(rows)

    return {
        "path": path, "header": header, "rows": rows,
        "grid": grid, "ts": ts, "epoch": epoch, "labels": labels,
        "gates": gate_idx, "dops": dop_idx, "has_doppler": has_doppler,
    }


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def flatten(g):
    out = []
    for row in g:
        for gate in row:
            out.extend(gate)
    return out


def gate_profile(ds):
    """Mean energy per range gate over all frames."""
    prof = {}
    for gi in ds["gates"]:
        vals = [f[gi][d] for f in ds["grid"] for d in range(len(ds["dops"]) or 1)]
        prof[gi] = st.fmean(vals) if vals else 0.0
    return prof


def dop_profile(ds):
    prof = {}
    for di in ds["dops"]:
        vals = [f[gi][di] for f in ds["grid"] for gi in ds["gates"]]
        prof[di] = st.fmean(vals) if vals else 0.0
    return prof


def pct(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(q * (len(s) - 1))))
    return s[k]


def label_runs(labels):
    runs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((start, i, labels[start]))
            start = i
    return runs


def verdict(ok, msg):
    return f"  [{'PASS' if ok else 'WARN'}] {msg}"


# --------------------------------------------------------------------------- #
# text checks
# --------------------------------------------------------------------------- #

LEGEND = {0: "unlabeled", 1: "empty", 2: "human", 3: "cat", 4: "human+cat", 5: "other"}


def report_meta(ds, all_digests):
    print("\n=== 1. FILE & TIMING ===")
    n = len(ds["ts"])
    print(f"  {ds['path']}")
    print(f"  rows {n}  columns {len(ds['header'])}  "
          f"grid {len(ds['gates'])} gates x {max(len(ds['dops']), 1)} doppler bins")

    dup = [p for p, dg in all_digests.items() if dg == all_digests[ds["path"]] and p != ds["path"]]
    if dup:
        print(f"  [WARN] byte-identical to {', '.join(dup)} -- passing both to a trainer "
              f"will double-count every row")

    if n < 2:
        print("  [WARN] fewer than 2 frames; nothing to check")
        return

    dt = [(b - a) / 1000.0 for a, b in zip(ds["ts"], ds["ts"][1:])]
    back = [i for i in range(1, len(ds["ts"])) if ds["ts"][i] < ds["ts"][i - 1]]
    if back:
        print(f"  [WARN] {len(back)} backward jump(s) in ts_us at row(s) {back[:6]}"
              f" -> this file concatenates {len(back) + 1} sessions")
        print("         run-CV still works, but epoch_us and any time-ordered split are"
              " unreliable. Prefer keeping one file per session.")
    med = st.median(dt)
    print(f"  span {(ds['ts'][-1] - ds['ts'][0]) / 1e6:.1f} s   "
          f"frame period {med:.1f} ms ({1000.0 / med:.2f} Hz)")
    if not back:
        jitter = pct(dt, 0.95) - pct(dt, 0.05)
        print(verdict(1.0 < med < 500.0, "period plausible (expect ~211 ms / 4.73 Hz)"))
        print(f"  inter-frame jitter (p05-p95): {jitter:.1f} ms")
        if jitter > 30:
            print("        ^ jitter this large suggests USB buffering or host stalls")

    frames = [int(r[ds["header"].index("frame")]) for r in ds["rows"]] \
        if "frame" in ds["header"] else []
    if frames and not back:
        span = frames[-1] - frames[0] + 1
        gaps = span - len(frames)
        print(verdict(gaps == 0, f"frame index {frames[0]}..{frames[-1]}, "
                                 f"{gaps} missing of {span} (dropped frames)"))
    elif frames:
        print(f"  frame index runs {frames[0]}..{frames[-1]} across sessions "
              f"(restarts at each capture start)")


def report_values(ds):
    print("\n=== 2. VALUE RANGE ===")
    vals = flatten(ds["grid"])
    nz = [v for v in vals if v > 0]
    zero = 100.0 * (len(vals) - len(nz)) / max(len(vals), 1)
    mx = max(vals) if vals else 0.0
    print(f"  zeros {zero:.1f}%   max {mx:.0f}   p99 {pct(nz, 0.99):.0f}   "
          f"median(non-zero) {st.median(nz) if nz else 0:.0f}")

    ratio = (mx / max(st.median(nz), 1e-9)) if nz else 0
    print(verdict(ratio > 100, f"dynamic range {ratio:.0f}x "
                               f"(radar powers should span decades; ~1x means dead input)"))

    # This sensor emits a small noise value in every cell rather than exact zeros,
    # so "how many zeros" is not informative. What matters is how much of the map
    # sits near the floor versus carrying real energy.
    tiny = sum(1 for v in vals if v < 0.001 * mx) / max(len(vals), 1)
    print(f"  cells below 0.1% of max: {100 * tiny:.0f}%")
    print(verdict(tiny > 0.5, "most of the map is near the noise floor (expected for an "
                              "empty-ish scene); a low value means everything is saturated"))
    if nz and max(nz) > 4.0e9:
        print("  [WARN] values exceed uint32 range -- check the firmware cell mode")


def report_range(ds):
    print("\n=== 3. RANGE PROFILE ===")
    prof = gate_profile(ds)
    total = sum(prof.values()) or 1.0
    print("  gate   mean energy    share")
    for gi in ds["gates"]:
        share = 100.0 * prof[gi] / total
        bar = "#" * int(round(share / 2))
        print(f"   {gi:2d}   {prof[gi]:11.1f}   {share:5.1f}% {bar}")

    near = sum(prof[g] for g in ds["gates"] if g <= 1)
    print(verdict(near / total > 0.3,
                  f"gates 0-1 hold {100 * near / total:.0f}% of energy "
                  f"(antenna coupling -- expected, but it swamps the scene)"))

    low = [g for g in ds["gates"] if g >= 6]
    if low:
        tail = max(prof[g] for g in low)
        print(verdict(tail < 0.05 * total, "far gates are quiet (noise floor, not a mirror)"))

    # Which gate stands out beyond the smooth decay?
    body = [prof[g] for g in ds["gates"] if 2 <= g <= len(ds["gates"]) - 2]
    if len(body) >= 4:
        bg = st.median(body) or 1.0
        best_g = max((g for g in ds["gates"] if g >= 2), key=lambda g: prof[g], default=None)
        if best_g is not None:
            fold = prof[best_g] / bg
            print(verdict(fold > 2.0,
                          f"gate {best_g} is {fold:.1f}x the local floor -- a target sits there "
                          f"(~{best_g * 0.7:.1f} m)"))


def report_doppler(ds):
    print("\n=== 4. DOPPLER AXIS ===")
    if not ds["has_doppler"]:
        print("  no doppler columns (report-mode capture); skipping")
        return
    prof = dop_profile(ds)
    total = sum(prof.values()) or 1.0
    peak = max(prof, key=prof.get)
    print(f"  peak bin {peak} ({100 * prof[peak] / total:.0f}% of energy)")
    for di in ds["dops"]:
        share = 100.0 * prof[di] / total
        print(f"   d{di:02d} {share:5.1f}% {'#' * int(round(share / 2))}")

    if peak in (0, len(ds["dops"]) - 1):
        print(verdict(False, f"peak at edge bin {peak} -- axis may not be fftshift'ed"))
    else:
        print(verdict(True, f"peak is interior (bin {peak}) -- consistent with fftshift'ed DC "
                            f"at N/2 for N={len(ds['dops'])}"))

    # symmetry around the peak: a static scene leaks evenly, motion does not
    top = prof[peak] or 1.0
    lo = [prof.get(peak - k, 0) for k in (1, 2)]
    hi = [prof.get(peak + k, 0) for k in (1, 2)]
    if lo[0] and hi[0]:
        a, b = lo[0] / top, hi[0] / top
        print(f"  neighbours: -1 bin {a:.2f}x peak, +1 bin {b:.2f}x peak "
              f"(skew {max(a, b) / max(min(a, b), 1e-9):.1f}x)")
        if max(a, b) / max(min(a, b), 1e-9) < 1.5:
            print("        ^ symmetric => DC sits exactly on this bin (static scene)")
        else:
            print("        ^ skewed => either slow drift or DC falls between bins; "
                  "confirm with a toward/away walk")


def report_temporal(ds):
    print("\n=== 5. TEMPORAL COHERENCE ===")
    if len(ds["grid"]) < 3:
        print("  too few frames")
        return
    flat = [[v for g in f for v in g] for f in ds["grid"]]

    def corr(a, b):
        n = len(a)
        ma, mb = st.fmean(a), st.fmean(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        da = math.sqrt(sum((x - ma) ** 2 for x in a))
        db = math.sqrt(sum((y - mb) ** 2 for y in b))
        return num / (da * db) if da and db else 0.0

    # log-compress so one bright cell does not dominate
    lg = [[math.log1p(v) for v in row] for row in flat]
    lags = [corr(lg[i], lg[i + 1]) for i in range(len(lg) - 1)]
    m = st.fmean(lags) if lags else 0.0
    print(f"  mean lag-1 correlation between consecutive frames: {m:.3f}")
    print(verdict(m > 0.5, "frames are temporally smooth (real measurements, not independent noise)"))

    ref = corr(lg[0], lg[len(lg) // 2]) if len(lg) > 2 else 0.0
    print(f"  correlation first-vs-middle frame: {ref:.3f} (scene drift indicator)")


def separability(ds, gate_a, gate_b):
    """Per-range-gate Cohen's d between two label groups, on log1p counts."""
    ga, gb = [], []
    for f, lab in zip(ds["grid"], ds["labels"]):
        if lab == gate_a:
            ga.append([math.log1p(sum(g)) for g in f])
        elif lab == gate_b:
            gb.append([math.log1p(sum(g)) for g in f])
    if len(ga) < 3 or len(gb) < 3:
        return None

    out = []
    for gi in range(len(ga[0])):
        a = [row[gi] for row in ga]
        b = [row[gi] for row in gb]
        ma, mb = st.fmean(a), st.fmean(b)
        va = st.pvariance(a) if len(a) > 1 else 0.0
        vb = st.pvariance(b) if len(b) > 1 else 0.0
        sd = math.sqrt((va + vb) / 2.0) or 1e-9
        out.append(((ma - mb) / sd, gi, ma, mb))
    out.sort(key=lambda t: -abs(t[0]))
    return out


def report_labels(ds, compare=None):
    print("\n=== 6. LABEL SEPARABILITY ===")
    counts = {}
    for lab in ds["labels"]:
        counts[lab] = counts.get(lab, 0) + 1
    print("  " + ", ".join(f"{LEGEND.get(k, k)}({k})={v}" for k, v in sorted(counts.items())))

    missing = [c for c in (1, 2, 3) if counts.get(c, 0) == 0]
    if missing:
        print(f"  [WARN] no data for: {', '.join(LEGEND[c] for c in missing)} "
              f"-- you cannot train or validate that class yet")

    groups = [c for c in sorted(counts) if c != 0 and counts[c] >= 3]
    if len(groups) < 2:
        print("  [WARN] fewer than two labelled groups; skipping separation test")
        return

    if compare:
        a, b = compare
        if counts.get(a, 0) < 3 or counts.get(b, 0) < 3:
            print(f"  [WARN] --compare {a},{b}: not enough frames in one of them")
            return
    else:
        # default: the two most-populated classes
        a, b = sorted(groups, key=lambda c: -counts[c])[:2]

    res = separability(ds, a, b)
    if not res:
        print("  [WARN] not enough frames per group")
        return

    print(f"\n  {LEGEND.get(a, a)} (n={counts[a]}) vs {LEGEND.get(b, b)} (n={counts[b]}), "
          f"per-gate Cohen's d on log1p energy:")
    for d, gi, ma, mb in res[:6]:
        print(f"   gate {gi:2d}  d={d:+5.2f}   mean {ma:.2f} vs {mb:.2f}   "
              f"{'#' * min(30, int(abs(d) * 10))}")
    best = abs(res[0][0])
    print(verdict(best > 0.8, f"strongest gate separation |d|={best:.2f} "
                              f"(>0.8 is a large effect; <0.2 means the labels look alike)"))


def report_classifier(ds, seed):
    print("\n=== 7. BASELINE CLASSIFIER + PERMUTATION CONTROL ===")
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score, StratifiedKFold
    except ImportError as exc:
        print(f"  skipped ({exc}); install numpy + scikit-learn for this check")
        return

    X, y = [], []
    for f, lab in zip(ds["grid"], ds["labels"]):
        if lab == 0:
            continue
        X.append([math.log1p(v) for g in f for v in g])
        y.append(lab)
    if len(set(y)) < 2 or len(y) < 12:
        print("  [WARN] need >=2 classes and >=12 labelled frames")
        return

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    # NOTE: labels are 1..5, so bincount has a zero at index 0 for "unlabeled".
    # Taking min() over the raw bincount would yield 0 splits.
    present = np.bincount(y)[np.bincount(y) > 0]
    n_splits = int(min(5, present.min()))
    if n_splits < 2:
        print(f"  [WARN] smallest class has {present.min()} frame(s); need >=2 for CV")
        return
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def score(labels):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, class_weight="balanced"))
        return cross_val_score(clf, X, labels, cv=cv).mean()

    real = score(y)
    rng = np.random.default_rng(seed)
    perm = [score(rng.permutation(y)) for _ in range(5)]
    chance = max(np.bincount(y)) / len(y)

    print(f"  frames {len(y)}  features {X.shape[1]}  classes {sorted(set(y.tolist()))}")
    print(f"  real labels     : {real:.3f}")
    print(f"  shuffled labels : {np.mean(perm):.3f} +- {np.std(perm):.3f}   (this is your null)")
    print(f"  majority class  : {chance:.3f}")
    print(verdict(real > np.mean(perm) + 0.10,
                  f"real {real:.3f} vs null {np.mean(perm):.3f} "
                  f"-> {'real signal' if real > np.mean(perm) + 0.10 else 'NOISE: labels do not separate'}"))


# --------------------------------------------------------------------------- #
# ASCII visualisation (no dependencies)
# --------------------------------------------------------------------------- #

def ascii_heatmap(ds, width=76):
    """Range vs time. Rows = gates, columns = time."""
    frames = ds["grid"]
    n = len(frames)
    if n == 0:
        return
    heat = [[sum(fr[gi]) for fr in frames] for gi in ds["gates"]]
    cols = min(width, n)
    step = n / cols
    red = []
    for row in heat:
        agg = []
        for c in range(cols):
            a, b = int(c * step), max(int((c + 1) * step), int(c * step) + 1)
            chunk = row[a:b]
            agg.append(math.log1p(st.fmean(chunk)) if chunk else 0.0)
        red.append(agg)

    lo = pct([v for r in red for v in r], 0.05)
    hi = pct([v for r in red for v in r], 0.99)
    span = (hi - lo) or 1.0

    print("\n  RANGE vs TIME  (rows = gate, left-to-right = time, log1p scale)")
    print("      " + "".join(str((c // 10) % 10) for c in range(cols)))
    for gi, row in zip(ds["gates"], red):
        line = "".join(RAMP[min(len(RAMP) - 1, max(0, int((v - lo) / span * (len(RAMP) - 1))))]
                       for v in row)
        print(f"   g{gi:02d} |{line}|")

    print("      label timeline:")
    line = [" "] * cols
    for a, b, lab in label_runs(ds["labels"]):
        ch = {0: "?", 1: ".", 2: "H", 3: "C", 4: "B", 5: "o"}.get(lab, "o")
        for c in range(int(a * cols / n), min(cols, int(b * cols / n) + 1)):
            line[c] = ch
    print("      " + "".join(line))
    print("      legend: H=human C=cat B=both .=empty ?=unlabeled o=other")


def ascii_doppler(ds):
    if not ds["has_doppler"]:
        return
    prof = dop_profile(ds)
    mx = max(prof.values()) or 1.0
    print("\n  DOPPLER PROFILE (mean energy per bin)")
    for di in ds["dops"]:
        w = int(round(prof[di] / mx * 40))
        print(f"   d{di:02d} |{'#' * w}{' ' * (40 - w)}|")


# --------------------------------------------------------------------------- #
# matplotlib plots
# --------------------------------------------------------------------------- #

def make_plot(ds, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        print(f"\n  plots skipped ({exc}); pip install matplotlib")
        return

    frames = np.array([[[v for v in g] for g in f] for f in ds["grid"]], dtype=float)
    # frames: (time, gate, doppler)
    rt = np.log1p(frames.sum(axis=2)).T          # (gate, time)
    dg = np.log1p(frames.mean(axis=0))           # (gate, doppler)
    labels = np.array(ds["labels"], dtype=int)

    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(os.path.basename(ds["path"]))

    im = ax[0][0].imshow(rt, aspect="auto", origin="lower", cmap="magma",
                         extent=[0, len(frames), -0.5, len(ds["gates"]) - 0.5])
    ax[0][0].set(title="range vs time (sum over doppler)", xlabel="frame", ylabel="range gate")
    fig.colorbar(im, ax=ax[0][0], label="log1p energy")

    for a, b, lab in label_runs(labels.tolist()):
        ax[0][0].axvspan(a, b, color="cyan", alpha=0.12)
        ax[0][0].text(a, len(ds["gates"]) - 1.2, LEGEND.get(lab, str(lab))[:3],
                      fontsize=7, color="white")

    for lab in sorted(set(labels.tolist())):
        if lab == 0:
            continue
        m = labels == lab
        prof = np.log1p(frames[m].sum(axis=2)).mean(axis=0)
        ax[0][1].plot(ds["gates"], prof, marker="o", ms=3,
                      label=f"{LEGEND.get(lab, lab)} (n={m.sum()})")
    ax[0][1].set(title="mean range profile per label", xlabel="range gate", ylabel="log1p energy")
    ax[0][1].legend(fontsize=8)
    ax[0][1].grid(alpha=0.3)

    if ds["has_doppler"]:
        dm = np.log1p(frames.mean(axis=0))       # (gate, doppler)
        im2 = ax[0][2].imshow(dm, aspect="auto", origin="lower", cmap="viridis")
        ax[0][2].set(title="mean doppler x range", xlabel="doppler bin", ylabel="range gate")
        fig.colorbar(im2, ax=ax[0][2], label="log1p energy")

        dp = dm.mean(axis=0)
        ax[1][0].plot(ds["dops"], dp, marker="o", ms=4)
        ax[1][0].set(title="doppler profile", xlabel="doppler bin", ylabel="log1p energy")
        ax[1][0].grid(alpha=0.3)
        ax[1][0].axvline(int(np.argmax(dp)), color="r", ls="--", lw=0.8, label="peak")
        ax[1][0].legend(fontsize=8)
    else:
        ax[0][2].axis("off")
        ax[1][0].axis("off")

    # PCA of flattened frames, coloured by label
    try:
        flat = np.log1p(frames.reshape(len(frames), -1))
        flat = flat - flat.mean(axis=0)
        u, s, vt = np.linalg.svd(flat, full_matrices=False)
        pcs = u[:, :2] * s[:2]
        var = (s ** 2 / (s ** 2).sum())[:2] * 100
        for lab in sorted(set(labels.tolist())):
            m = labels == lab
            ax[1][1].scatter(pcs[m, 0], pcs[m, 1], s=18, alpha=0.8,
                             label=LEGEND.get(lab, str(lab)))
        ax[1][1].set(title="PCA of frames", xlabel=f"PC1 ({var[0]:.0f}%)",
                     ylabel=f"PC2 ({var[1]:.0f}%)")
        ax[1][1].legend(fontsize=8)
        ax[1][1].grid(alpha=0.3)
    except Exception as exc:                      # noqa: BLE001
        ax[1][1].text(0.5, 0.5, f"PCA failed: {exc}", ha="center")
        ax[1][1].axis("off")

    # per-gate separability
    groups = [c for c in sorted(set(labels.tolist())) if c != 0]
    if len(groups) >= 2:
        a, b = groups[0], groups[1]
        res = separability(ds, a, b) or []
        if res:
            ds_sorted = sorted(res, key=lambda t: t[1])
            ax[1][2].bar([t[1] for t in ds_sorted], [t[0] for t in ds_sorted],
                         color=["#4a7" if t[0] > 0 else "#a47" for t in ds_sorted])
            ax[1][2].axhline(0, color="k", lw=0.8)
            ax[1][2].axhline(0.8, color="r", ls=":", lw=0.8)
            ax[1][2].axhline(-0.8, color="r", ls=":", lw=0.8)
            ax[1][2].set(title=f"per-gate Cohen's d: {LEGEND.get(a, a)} vs {LEGEND.get(b, b)}",
                         xlabel="range gate", ylabel="d")
            ax[1][2].grid(alpha=0.3)
    else:
        ax[1][2].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"\n  plot written to {path}")


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Sanity-check an HMMD RDMAP capture")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--plot", help="write a PNG summary to this path")
    ap.add_argument("--no-ascii", action="store_true", help="skip ASCII heatmaps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", help="class pair for separability, e.g. 3,2 (cat vs human)")
    ap.add_argument("--all", action="store_true", help="analyse every input file")
    args = ap.parse_args()

    compare = None
    if args.compare:
        try:
            a, b = (int(x) for x in args.compare.split(","))
            compare = (a, b)
        except ValueError:
            raise SystemExit("--compare expects two labels like 3,2")

    paths = []
    for pat in args.inputs:
        paths.extend(sorted(glob.glob(pat)) or [pat])

    digests = {p: file_digest(p) for p in paths}

    # skip byte-identical duplicates unless asked
    seen = {}
    unique = []
    for p in paths:
        d = digests[p]
        if d in seen and not args.all:
            print(f"(skipping {p}: identical to {seen[d]})")
            continue
        seen[d] = p
        unique.append(p)

    for p in unique:
        ds = load(p)
        print("=" * 78)
        report_meta(ds, digests)
        report_values(ds)
        report_range(ds)
        report_doppler(ds)
        report_temporal(ds)
        report_labels(ds, compare)
        report_classifier(ds, args.seed)
        if not args.no_ascii:
            print("\n=== 8. VISUAL ===")
            ascii_heatmap(ds)
            ascii_doppler(ds)
        if args.plot:
            out = args.plot if len(unique) == 1 else \
                f"{os.path.splitext(args.plot)[0]}_{os.path.basename(p)}.png"
            make_plot(ds, out)

    print("\n" + "=" * 78)
    print("Reading the results:")
    print("  - gates 0-1 dominating is normal (antenna coupling), not a bug")
    print("  - a bright band in the heatmap that lines up with a label run = real signal")
    print("  - classifier real-vs-null is the decisive test; features are per-frame,")
    print("    so temporal windows are NOT captured here (use train_baseline.py for that)")


if __name__ == "__main__":
    random.seed(0)
    main()
