#!/usr/bin/env python3
"""
Radar feature extraction for HMMD RDMAP captures.

Standard library only. The point is to do the radar signal processing with
explicit, interpretable DSP and hand a *small* number of features to whatever
model comes next -- because ~500 windows cannot support 640 of them.

What the sensor gives us
------------------------
A range-Doppler map per frame: 20 Doppler bins x 16 range gates, unsigned
counts (squared amplitude, i.e. POWER only -- no complex phase, so no phase
based micro-motion, no breathing amplitude in mm). Frames arrive at 4.73 Hz.

Confirmed empirically:
  * Doppler bin 10 is DC (fft-shifted, energy peaks there in every capture).
  * Gates 0-1 are antenna coupling, not scene (~53-88% of all energy).
  * A static reflector sits around gate 3, so targets are changes on top of it.

Because frame rate is only 4.73 Hz, gait *cadence* cannot be measured (cat
stride ~3-4 Hz aliases). Gait information lives in the Doppler spread *within*
each frame, which is sampled at the chirp rate.

Vocabulary
----------
    P[g][d]   raw power, gate g (0..15), Doppler bin d (0..19)
    B[g][d]   clutter background, per-session median of P  (MTI reference)
    M[g][d]   max(P - B, 0)  -- clutter-cancelled "moving target" power
    static    energy in the DC band  (bins 9,10,11)  -- breathing / still target
    dynamic   energy outside it                       -- gross motion
"""

import csv
import math
import statistics as st

DOP_BINS = 20
RNG_GATES = 16
DC_BINS = (9, 10, 11)
COUPLING_GATES = (0, 1)
MIN_GATE = 2                     # first gate treated as scene, not coupling
CELL_RE = ("d", "g")             # d<bin>g<gate>


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def cell_map(header):
    """(row_index, gate, doppler) for every RDMAP cell, plus the index layout."""
    cells = []
    for i, name in enumerate(header):
        if len(name) > 2 and name[0] == "d" and "g" in name:
            d, g = name[1:].split("g", 1)
            cells.append((i, int(g), int(d)))
        elif len(name) == 4 and name[0] == "c" and name[1:].isdigit():
            k = int(name[1:])          # legacy name from a mid-stream capture
            cells.append((i, k % RNG_GATES, k // RNG_GATES))
    return cells


def read_capture(path):
    """Return (powers, labels, ts_us) where powers[t][gate][dop]."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        idx = {n: i for i, n in enumerate(header)}
        cells = cell_map(header)
        if not cells:
            raise SystemExit(f"{path}: no RDMAP cells found")
        li = idx.get("label")
        ti = idx.get("ts_us")

        powers, labels, ts = [], [], []
        for row in reader:
            if not row or len(row) != len(header):
                continue
            grid = [[0.0] * DOP_BINS for _ in range(RNG_GATES)]
            for i, g, d in cells:
                try:
                    grid[g][d] = float(row[i])
                except ValueError:
                    pass
            powers.append(grid)
            labels.append(int(row[li]) if li is not None else 0)
            ts.append(int(row[ti]) if ti is not None else len(ts))
    return powers, labels, ts


def split_sessions(ts):
    """Frame indices grouped into sessions, breaking on timestamp resets/gaps."""
    if not ts:
        return []
    pos = [(b - a) for a, b in zip(ts, ts[1:])]
    period = st.median([p for p in pos if p > 0]) if any(p > 0 for p in pos) else 1
    bounds = [0]
    for i, d in enumerate(pos, start=1):
        if d < 0 or d > 4 * period:
            bounds.append(i)
    bounds.append(len(ts))
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 2]


def label_runs(labels):
    """Contiguous same-label stretches, used as CV folds."""
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((start, i, labels[start]))
            start = i
    return runs


# --------------------------------------------------------------------------- #
# clutter / normalisation
# --------------------------------------------------------------------------- #

def clutter_background(powers):
    """Per-(gate,Doppler) median over a session -- the static scene.

    Static clutter (coupling, walls, the reflector at gate 3) is present in
    every frame, so it dominates the median. Intermittent targets do not.
    """
    return [[st.median([p[g][d] for p in powers]) for d in range(DOP_BINS)]
            for g in range(RNG_GATES)]


def subtract(p, b):
    return [[p[g][d] - b[g][d] if p[g][d] > b[g][d] else 0.0
             for d in range(DOP_BINS)] for g in range(RNG_GATES)]


def coupling_gain(p):
    """Energy in the coupling gates -- a proxy for TX level / session gain."""
    return sum(p[g][d] for g in COUPLING_GATES for d in range(DOP_BINS))


def normalise(p, eps=1.0):
    """Divide by coupling energy: removes gain and distance drift.

    Keeping gates 0-1 and dividing by them beats simply dropping them, because
    they measure the transmitter/session state we want to cancel.
    """
    g = coupling_gain(p) + eps
    return [[p[gg][d] / g for d in range(DOP_BINS)] for gg in range(RNG_GATES)]


def flat(m):
    return [m[g][d] for g in range(RNG_GATES) for d in range(DOP_BINS)]


# --------------------------------------------------------------------------- #
# physics descriptors
# --------------------------------------------------------------------------- #

def _entropy(weights):
    total = sum(weights)
    if total <= 0:
        return 0.0
    h = 0.0
    for w in weights:
        if w > 0:
            q = w / total
            h -= q * math.log(q)
    return h / math.log(len(weights)) if len(weights) > 1 else 0.0


def frame_features(p, background=None):
    """Interpretable descriptors of one frame.

    `background` enables clutter cancellation; without it the static reflector
    and coupling leak straight into every 'motion' estimate.
    """
    m = subtract(p, background) if background is not None else \
        [[max(p[g][d], 0.0) for d in range(DOP_BINS)] for g in range(RNG_GATES)]

    dyn_bins = [d for d in range(DOP_BINS) if d not in DC_BINS]
    scene = range(MIN_GATE, RNG_GATES)

    motion_g = [sum(m[g][d] for d in dyn_bins) for g in scene]
    static_g = [sum(m[g][d] for d in DC_BINS) for g in scene]
    motion_tot = sum(motion_g)
    static_tot = sum(static_g)

    # range distribution of the *moving* energy
    if motion_tot > 0:
        r_cent = sum(g * e for g, e in zip(scene, motion_g)) / motion_tot
        r_var = sum(e * (g - r_cent) ** 2 for g, e in zip(scene, motion_g)) / motion_tot
        r_spread = math.sqrt(r_var)
    else:
        r_cent = r_spread = 0.0
    peak_gate = scene[max(range(len(motion_g)), key=lambda i: motion_g[i])]

    # Doppler distribution of the moving energy (signed off DC)
    dop_w = [sum(m[g][d] for g in scene) for d in range(DOP_BINS)]
    dyn_w = [(d, dop_w[d]) for d in dyn_bins]
    dyn_sum = sum(w for _, w in dyn_w)
    if dyn_sum > 0:
        dop_cent = sum((d - 10) * w for d, w in dyn_w) / dyn_sum
        dop_var = sum(w * ((d - 10) - dop_cent) ** 2 for d, w in dyn_w) / dyn_sum
        dop_spread = math.sqrt(dop_var)
        dop_skew = (sum(w * ((d - 10) - dop_cent) ** 3 for d, w in dyn_w) / dyn_sum
                    / (dop_spread ** 3) if dop_spread > 0 else 0.0)
    else:
        dop_cent = dop_spread = dop_skew = 0.0
    dop_entropy = _entropy([w for _, w in dyn_w])

    # positive/negative velocity asymmetry (robust to unknown axis sign)
    pos = sum(w for d, w in dyn_w if d > 10)
    neg = sum(w for d, w in dyn_w if d < 10)
    dop_asym = (pos - neg) / (pos + neg) if (pos + neg) > 0 else 0.0

    # limb-like (fast) vs body-like (slow) Doppler energy: the gait descriptor
    slow = sum(w for d, w in dyn_w if 1 <= abs(d - 10) <= 3)
    fast = sum(w for d, w in dyn_w if abs(d - 10) >= 4)
    limb_body = fast / slow if slow > 0 else 0.0

    # CFAR-ish detection statistics.
    # NOTE: take the noise floor from the RAW frame. After median clutter
    # subtraction over half the cells are exactly 0, so median(M) is 0 and any
    # SNR built on it is identically 0.
    raw_cells = [p[g][d] for g in scene for d in range(DOP_BINS)]
    noise = st.median(raw_cells) if raw_cells else 0.0
    cells = [m[g][d] for g in scene for d in range(DOP_BINS)]
    peak = max(cells) if cells else 0.0
    active = sum(1 for c in cells if c > 5.0 * noise) if noise > 0 else 0

    return {
        "motion_log": math.log1p(motion_tot),
        "static_log": math.log1p(static_tot),
        "static_dyn_ratio": math.log1p(static_tot) - math.log1p(motion_tot),
        "range_centroid": r_cent,
        "range_spread": r_spread,
        "range_peak_gate": float(peak_gate),
        "range_entropy": _entropy(motion_g),
        "doppler_centroid": dop_cent,
        "doppler_spread": dop_spread,
        "doppler_skew": dop_skew,
        "doppler_entropy": dop_entropy,
        "doppler_asymmetry": dop_asym,
        "limb_body_ratio": limb_body,
        "cfar_snr": (peak / noise) if noise > 0 else 0.0,
        "active_cells": float(active),
        "total_log": math.log1p(sum(p[g][d] for g in scene for d in range(DOP_BINS))),
    }


PHYS_KEYS = list(frame_features(
    [[1.0] * DOP_BINS for _ in range(RNG_GATES)]).keys())


def temporal_features(seq):
    """Window statistics over a sequence of per-frame feature dicts."""
    out = {}
    if not seq:
        return out
    for k in PHYS_KEYS:
        vals = [f[k] for f in seq]
        out[f"{k}_mean"] = st.fmean(vals)
        out[f"{k}_std"] = st.pstdev(vals) if len(vals) > 1 else 0.0
        out[f"{k}_max"] = max(vals)
    # motion burstiness: cats move in darts, humans more continuously
    mot = [f["motion_log"] for f in seq]
    out["motion_burst_frac"] = sum(1 for v in mot if v > 0.5 * max(mot)) / len(mot)
    # always emit, so the feature vector length never changes with --window
    out["motion_lag1_autocorr"] = 0.0
    if len(mot) > 2:
        mu = st.fmean(mot)
        var = st.pvariance(mot)
        if var > 0:
            out["motion_lag1_autocorr"] = sum(
                (mot[i] - mu) * (mot[i + 1] - mu) for i in range(len(mot) - 1)
            ) / (var * (len(mot) - 1))
    return out


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: radar_features.py <capture.csv>")

    powers, labels, ts = read_capture(sys.argv[1])
    sessions = split_sessions(ts)
    print(f"{sys.argv[1]}: {len(powers)} frames, {len(sessions)} session(s)")

    a, b = sessions[0]
    bg = clutter_background(powers[a:b])
    print("\nclutter background (RAW, gates 0-6 x bins 8-12):")
    for g in range(7):
        print("  g%02d " % g + " ".join(f"{bg[g][d]:9.1f}" for d in range(8, 13)))

    print("\nper-frame physics features (first 4 frames of session 0):")
    feats = [frame_features(p, bg) for p in powers[a:min(a + 4, b)]]
    for i, f in enumerate(feats):
        print(f"  frame {i}:")
        for k in PHYS_KEYS:
            print(f"    {k:20s} {f[k]:10.3f}")

    print(f"\n{len(PHYS_KEYS)} per-frame features; "
          f"{len(temporal_features(feats))} window features over a 4-frame window")
    print("label runs:", label_runs(labels)[:8], "...")
