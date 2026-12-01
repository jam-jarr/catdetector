# HMMD mmWave — Doppler RDMAP capture for cat/human classification

Data-acquisition harness for training a small classifier that distinguishes a cat
passing under a ceiling-mounted 24 GHz mmWave sensor from a human doing the same.

The sensor's built-in detector (normal mode) only reports `presence` + one distance
gate. This project bypasses it: the module is put into **debug mode** and the raw
**range–Doppler map** (20 Doppler bins × 16 range gates = 320 cells, ~10 Hz) is
streamed to the PC as CSV with timestamps and live labels.

## What's here

| File | Purpose |
|---|---|
| `hmmd_doppler_logger/hmmd_doppler_logger.ino` | ESP32 firmware: drives the radar mode, parses frames, streams CSV over USB |
| `tools/capture.py` | Host capture: builds a real CSV header, adds absolute `epoch_us`, relays label keystrokes |
| `tools/sanity_check.py` | Visual + numeric sanity check of a capture (stdlib-only core) |
| `tools/radar_features.py` | Radar DSP: clutter cancellation, Doppler/range physics features (stdlib-only) |
| `tools/benchmark.py` | Feature-family x model x CV benchmark matrix, with bootstrap CIs |
| `tools/train_logreg_colab.py` | Deep logreg run for Colab: nested grid, OOF probabilities, block aggregation, learning curve, model export |
| `tools/train_baseline.py` | Sanity-gate classifier — proves the data is separable before you build the real model |
| `tools/test_capture.py` | Offline self-test for the capture pipeline (stubbed serial, no hardware) |
| `tools/requirements.txt` | `pyserial`, `numpy`, `scikit-learn` |
| `catdetector.ino` | Superseded early normal-mode sketch, kept for reference |

---

## 1. Wiring

```
HMMD 3V3  ->  ESP32 3V3          (3.3 V only, 3.0-3.6 V; do NOT use 5 V)
HMMD GND  ->  ESP32 GND
HMMD TX   ->  ESP32 GPIO16       (firmware RADAR_RX_PIN)
HMMD RX   ->  ESP32 GPIO17       (firmware RADAR_TX_PIN)
HMMD OT2  ->  not connected
```

The module is 3.3 V logic. Do not power it from 5 V and do not feed 5 V into its RX.

## 2. Flashing

Arduino IDE, board = **ESP32 Dev Module**. The USB serial monitor baud **must be
921600** (the firmware runs the log link at that rate; see §5 for why).

If you see nothing but garbage after reset, your bridge chip is unhappy at 921600 —
change `LOG_BAUD` to `460800` in the `.ino` and pass `--baud 460800` to `capture.py`.
115200 will **not** work for debug mode.

---

## 3. Frame format — confirmed on hardware

Verified from a live capture (`#STAT ok=1775 emit=1775 sync=0 bytes=2286454`):

| Question | Answer |
|---|---|
| Header / tail | `AA BF 10 14` … `FD FC FB FA` — correct |
| Frame size | **1288 bytes exactly** (`bytes/ok` = 1288.14, `sync=0`) |
| Cell type | **`uint32` counts**, not `float32` |
| Frame rate | **4.73 Hz** (211.24 ms), not the 10 Hz the wiki implies |
| Radar link load | 53% of 115200 — **no frames dropped** |

The original `float32` interpretation produced denormals — the integer `29494` reads as
`4.133e-41`, because a small integer bit pattern *is* a denormal float. The firmware now
auto-detects this: if most non-zero cells read as float32 denormals (< 1.18e-38) it
switches to `uint32` and prints

```
#DETECT cells=u32 denorm=312/312
```

Press **`v`** to cycle `auto → f32 → u32` if you ever need to override it.

### What a first capture looks like (bench, sensor on a desk, no target)

Summed over gates, per Doppler bin:

```
d08     1 054
d09     6 117
d10    50 027   <-- peak
d11    30 264
d12       992
everything else < 1 100
```

Summed over Doppler bins, per range gate:

```
g00  32 106   \
g01  47 787    > 72% of ALL energy
g02   7 800
g03   2 484
g04   1 131
g09-g15   < 200 each
```

Two conclusions:

1. **Gates 0–1 are antenna coupling, not scene content.** 72% of total energy sits in
   the first 1.4 m with nothing in the room — the TX/RX leakage predicted earlier.
   `train_baseline.py` drops gates 0 and 1 by default (`--drop-gates ''` to keep them).
   If you ceiling-mount at 2.8 m your cat lands near gate 4, and this leakage is an
   uninformative constant you should divide out, not feed to a model.
2. **The Doppler axis is almost certainly fftshift'ed, with DC at bin 10.** The lobe is
   centred on bin 10 with energy at 9 and 11 — the signature of DC at index *N*/2 of an
   even-length 20-point transform. But the asymmetry (d11 ≈ 0.6·d10, d09 ≈ 0.12·d10) is
   *not* what pure spectral leakage looks like, so either the scene is drifting slowly
   or DC sits between bins. **Do not assume it — confirm it** (next subsection).

### Confirming the Doppler axis (2 minutes, before any velocity feature)

1. Debug mode, nobody in the room → note which bin holds the energy (currently 10).
2. Walk **toward** the sensor → energy shifts to one side.
3. Walk **away** → it shifts to the other side.

The bin that stays put is DC. That single experiment fixes both the sign convention and
the DC index, without which no velocity number is interpretable.

### If the framing ever stops parsing

Send **`x`** for a raw hex dump of the byte stream:

```
#RAW 12345678 AA BF 10 14 39 8C 2F 3B ...
```

Check the header, the byte spacing between headers, and the 4 bytes before the next
header. `#STALL ... tail=<hex>` lines show the last 64 bytes when no frame validates.

---

## 4. Collecting training data

```bash
pip install -r tools/requirements.txt

# interactive labelling; press c/h/n/b/o/0 to tag, q to quit
python3 tools/capture.py --port /dev/ttyUSB0 --reset --interactive \
        --out captures/today.csv
```

Keystrokes are relayed to the ESP32, which stamps every frame with the label that was
active when it arrived. Each label change also emits a `#LABEL <ts> <code>` line so
you can audit or re-derive labels later.

### Label codes

| Key | Code | Meaning |
|---|---|---|
| `n` | 1 | empty / no target |
| `h` | 2 | human only |
| `c` | 3 | cat only |
| `b` | 4 | human **and** cat |
| `o` | 5 | other (fan, curtain, false positive) |
| `0` | 0 | unlabeled |

### Recording protocol (suggested)

Because you want to *distinguish* cat from human, the negative examples matter as
much as the positives. Aim for roughly balanced, **separate** captures per class so
you can hold out whole sessions for testing:

| Scenario | Duration | Notes |
|---|---|---|
| cat walks under sensor | 3–5 min | let it move naturally; include sitting and grooming |
| cat sits still (breathing only) | 2 min | hardest case — this is where micro-Doppler earns its keep |
| human walks under / past | 3–5 min | vary speed, include standing still |
| human + cat together | 2 min | the `b` class |
| empty room | 3 min | baseline noise floor; also captures fan/AC if present |
| other | 2 min | curtains, pets other than cats, doors |

Record the same scenarios at **two mounting heights** if you can — the gate index of a
standing human shifts with height, and a model trained at one height may not transfer.

Keep sessions separate (one file per scenario is fine) so training/testing can be split
by session rather than by window. Adjacent 1 s windows overlap heavily, so a random
row split will report accuracy far above what you will actually get live.

---

## 5. Bandwidth budget — this turned out to be a non-issue

| | Report mode | Debug mode (**measured**) |
|---|---|---|
| Payload per frame | 45 B | 1,288 B |
| Frame rate | 10 Hz (nominal) | **4.73 Hz** (211.24 ms) |
| Radar link load @ 115200 | 450 B/s (3.9%) | 6,095 B/s (**53%**) |
| CSV text per frame | ~200 B | ~1,100 B (`uint32`) |
| CSV load @ 921600 | ~2 kB/s | ~5.2 kB/s (**6%**) |

The earlier worry that debug mode would overrun the 115200 radar link assumed the wiki's
10 Hz figure. The measured debug rate is **4.73 Hz** — about half of 10 Hz, consistent
with one 20-chirp RDMAP taking 20 × 10.56 ms — so the link sits at ~53% and `sync=0`
confirms nothing is being dropped.

Consequence: **921600 is no longer strictly required.** 460800 has ample headroom at
this rate. Just keep `LOG_BAUD` in the firmware and `--baud` in `capture.py` in sync.

The `frame` column is a monotonic counter of *received* frames, so any gap in it is a
real drop. Watch `#STAT ... sync=<n>` (bad-tail discards) and `ok` (valid frames).

---

## 6. CSV schema

### Debug mode (`#SCHEMA ... mode=debug dop=20 rng=16`)

```
ts_us, epoch_us, frame, label, d0g0, d0g1, ... d0g15, d1g0, ... d19g15
```

- `ts_us` — firmware timer, µs since boot (`esp_timer_get_time()`). Monotonic, resets on reboot.
- `epoch_us` — absolute Unix time in µs, anchored to the host clock when capture started.
  **Use this to correlate with anything external** (a webcam, a hand-written event log).
  Anchor jitter is a few ms.
- `frame` — count of validated frames received. Gaps ⇒ dropped frames.
- `label` — active label code (see table above).
- `d<bin>g<gate>` — one RDMAP cell, an **unsigned integer count** (0 for empty cells,
  up to ~30,000 for the strong returns at gates 0–1). It is a squared amplitude, so it
  spans several orders of magnitude — transform before modelling (`log1p` is the
  default in `train_baseline.py`). `bin` 0–19 is Doppler, `gate` 0–15 is range.
  Gate length is 0.70 m, so gate *g* is roughly *g* × 0.7 m. Doppler ordering and
  velocity scaling are still unconfirmed — see §8.

### Report mode (`--` press `r`; `#SCHEMA ... mode=report`)

```
ts_us, epoch_us, frame, label, presence, dist_cm, e00, e01, ... e15
```

`presence` is the module's own decision, `dist_cm` its own distance estimate, `e00`–`e15`
are the per-gate energies. This mode is useful as free ground truth to check your model
against, and it is the only mode where the built-in detector's answer is available per
frame.

---

## 7. Sanity-checking a capture

Run this **before** any modelling. It answers "is this real radar data that lines up
with my labels?" in about a second.

```bash
python3 tools/sanity_check.py tools/captures/cat_session.csv
python3 tools/sanity_check.py tools/captures/*.csv --plot out.png
```

The numeric report is **stdlib-only** — no numpy, matplotlib or scikit-learn needed. The
plots and the classifier check activate automatically if those are installed.

### What it checks

| # | Check | What a failure means |
|---|---|---|
| 1 | Timing, dropped frames, duplicate files | USB stalls, overruns, or the same file passed twice |
| 2 | Value range and dynamic range | Wrong cell type (`f32` vs `u32`), dead input, saturation |
| 3 | Range profile | No decay ⇒ mirror/multipath; no local bump ⇒ no target |
| 4 | Doppler profile | Peak at an edge bin ⇒ axis isn't fftshift'ed |
| 5 | Lag-1 temporal correlation | ~0 ⇒ you are recording noise, not measurements |
| 6 | Per-gate Cohen's *d* between labels | <0.2 on every gate ⇒ labels don't separate |
| 7 | Logistic regression, real vs shuffled labels | real ≈ null ⇒ **no signal**, stop and re-record |

Check 7 is the decisive one. It trains on single frames with a 5-fold split, then repeats
with the labels randomly permuted; the permuted score is your null. If the real score is
not clearly above it, there is nothing to learn and more model capacity will not help.

### Reading the ASCII heatmap

```
     0000000000111111111122222222223333333333444444444455555555556666666666777777
   g00 |#*#####%@*#############%@#######%%*#######################%%############%###|
   g01 |++**+##%@***+*++++++***%@##*+%%@@%%#*+*+++++++*++++++++++*+#@%#%%%##*++**#%#++|
   g02 |.----*###+==-::..:-----*%+#++#*####%+=: ..............-**%##*###*%*-=*##++==|
   ...
      label timeline:
      ??????????????................HHHHHHH..................HHHHHHHHHHH..........
```

Rows are range gates, columns are time. Vertical structure (a band that turns on and off)
is signal; uniform speckle is noise. The label timeline underneath is the thing to line
it up against — a bright stretch in `g02`/`g03` that coincides with `HHHHHHH` is exactly
what you want to see.

`--plot out.png` writes the same thing as a proper figure: range-vs-time heatmap, mean
range profile per label, Doppler×range image, Doppler profile, a PCA scatter of frames
coloured by label (this is your "clusters" view), and the per-gate *d* bars.

The PCA panel is the quickest answer to "do clusters exist?" — if the coloured blobs
overlap completely, no classifier will separate them.

### Note on duplicate captures

`capture.py` writes `name.csv` and rolls to `name_1.csv`, `name_2.csv`… if the firmware
mode changes mid-capture. If two files are byte-identical you probably copied one; the
checker detects that, skips the duplicate, and warns, because passing both to
`train_baseline.py` would double-count every row.

---

## 8. Training a baseline

```bash
# 1. check the inputs resolve, de-duplicate and are compatible (no numpy needed)
python3 tools/train_baseline.py 'tools/captures/*.csv' --list-inputs

# 2. train, holding out whole label runs
python3 tools/train_baseline.py 'tools/captures/*.csv' --cv run
```

Multiple input files are supported and encouraged: pass as many as you like (or a
quoted glob). Files are de-duplicated by content hash, and the script refuses to mix
captures with differing cell counts (e.g. debug-mode and report-mode). Group ids are
offset per file, so a label run never merges across two sessions.

`--list-inputs` prints rows, cell count and label totals per file, and flags any file
whose timestamps jump backwards — that means it is a concatenation of several sessions
and should be split back apart, because a run-based split cannot separate the sessions
inside it.

### Two-class mode: `--binary-cat`

```bash
python3 tools/train_baseline.py 'tools/captures/*.csv' --binary-cat
```

Collapses the problem to "is a cat present":

| Raw label | Becomes |
|---|---|
| 3 `cat`, 4 `human+cat` | **1 = `cat`** |
| 1 `empty`, 2 `human`, 5 `other` | **0 = `not-cat`** |
| 0 `unlabeled` | dropped, as always |

This stops the model spending capacity distinguishing *empty* from *human* — which is
not the question — and pools every non-cat capture into one class.

**Watch the baseline, not the accuracy.** On the current captures the pool is
533 cat vs 1954 not-cat windows, so always answering "not-cat" already scores
**78.6%**. The script therefore prints **balanced accuracy** (macro-averaged recall)
directly under the raw figure; that is the number to compare against the trivial
baseline. Folds coming from `empty.csv` / `human.csv` / `human2.csv` contain only the
negative class, so they measure the false-positive rate alone and drag pooled accuracy
towards the majority class.

Per 10-frame window it computes temporal **mean** and **std** per cell → features, then
trains a logistic regression with a **time-ordered** split. At the measured 4.73 Hz a
10-frame window is **2.1 s**, not 1 s. The run prints the actual frame period and window
duration so there is no guesswork.

Defaults worth knowing:

- `--drop-gates 0,1` — excludes the antenna-coupling bins (72% of raw energy).
- `--transform log1p` — compresses the 0…30,000 dynamic range of the counts.
- `--drop-gates ''` — keep everything, if you want to see the difference for yourself.

If accuracy is near chance for cat-vs-human, do not add model capacity — go back and
check mounting geometry and whether normalisation is destroying the amplitude
information. If it is high but the confusion matrix shows cat↔human swaps, that is the
expected failure mode and micro-Doppler features are the fix.

Offline annotation by timestamp (no live labelling) is supported — pass
`--labels labels.csv` where the CSV has `start_us,end_us,label` columns.

---

## 9. Benchmark: DSP features vs raw cells

`train_baseline.py` feeds 640 raw features to a model. With ~500 windows that is the
wrong trade: more parameters than evidence. `radar_features.py` does the radar signal
processing explicitly so the model can be small and interpretable.

```bash
python3 tools/radar_features.py tools/captures/multi.csv        # inspect the DSP
python3 tools/benchmark.py 'tools/captures/*.csv' --tasks cat_all cat_empty cat_human
```

### Pipeline (`radar_features.py`, stdlib only)

| Stage | What it does | Why |
|---|---|---|
| Clutter background | per-(gate,Doppler) **median over a session** (MTI reference) | static clutter is in every frame; intermittent targets are not |
| MTI subtraction | `M = max(P − B, 0)` | removes the static reflector at gate 3 and coupling drift |
| Coupling normalisation | divide the frame by gates 0–1 energy | cancels TX/gain/session drift instead of discarding it |
| DC split | bins 9–11 = static (breathing), rest = dynamic (motion) | separate "sitting still" from "walking" |
| Physics descriptors | 16 per-frame features | see below |

The 16 per-frame features: `motion_log`, `static_log`, `static_dyn_ratio`,
`range_centroid`, `range_spread`, `range_peak_gate`, `range_entropy`,
`doppler_centroid`, `doppler_spread`, `doppler_skew`, `doppler_entropy`,
`doppler_asymmetry`, `limb_body_ratio`, `cfar_snr`, `active_cells`, `total_log`.

Window statistics (mean / std / max plus burst fraction and lag-1 autocorrelation)
turn those into 50 features.

### Feature families (`benchmark.py`)

| ID | Contents | Dims |
|---|---|---|
| `f0` | raw cells, window mean+std | 640 |
| `f1` | coupling-normalised cells | 640 |
| `f2` | MTI clutter-cancelled cells | 640 |
| `f3` | physics descriptors, mean+std | 32 |
| `f4` | physics + temporal statistics | 50 |

Models: `logreg`, `gbm`, `svm` (RBF), `rf`. CV: `--cv loro` (default) or `loso`.
Metric is **balanced accuracy** with a **GROUP bootstrap CI** — resampling whole runs,
because windows inside a run are correlated and resampling rows would fake precision.

### How to read the result

- Compare rows **within** a table, never across tasks.
- **Overlapping CIs mean no difference.** Do not rank models inside the noise.
- If `f3` (32 dims) matches `f0` (640 dims), the DSP is doing the work and the model can
  stay small, fast and explainable — that is the headline result for a report.
- `cat_all` is the product metric. `cat_human` is the easy one (one feature already gets
  ~83 % balanced accuracy), so a good `cat_human` number does not mean cat detection works.

### Which features separate what (measured, n≈600)

| Feature | cat vs human | Note |
|---|---|---|
| `doppler_spread` | \|d\| = 1.28 | replicates in 2 sessions, same sign |
| `doppler_entropy` | \|d\| = 1.06 | |
| `active_cells` | \|d\| = 0.86 | also differs cat vs **empty** (34.8 vs 18.2) |
| `limb_body_ratio` | \|d\| = 0.67 | gait descriptor |

Caveat: `doppler_spread` barely separates cat from **empty** (5.35 vs 5.38) — it is a
*human* discriminator. That is exactly why `cat_all`/`cat_empty` are the metrics that
matter.

---

## 10. Known unknowns — status

Resolved against hardware: **(1) cell type** is `uint32`, **(2) debug frame rate** is
4.73 Hz.

Still open, treat as measurement tasks rather than bugs:

1. **Doppler axis calibration** — the chirp repetition interval is unstated, so the
   velocity scale of bins 0–19 is unknown. If the 20 chirps evenly fill the 211.24 ms
   frame then T_c = 10.56 ms, which would give v_max ≈ ±0.29 m/s and Δv ≈ 0.029 m/s —
   a narrow, fine-grained axis, which is what a *micro-motion* sensor wants. But a
   walking human (~1.4 m/s) would then alias badly, so verify before trusting it.
2. **DC bin index and sign convention** — §3 argues DC is at bin 10 (fftshift'ed), but
   the lobe asymmetry does not fit pure leakage. Two-minute test in §3 settles it.
3. **Whether energies are AGC-normalised or noise-floor-subtracted** — if so, absolute
   amplitude carries no RCS information and you must rely on structure rather than
   magnitude. Compare an empty room with a still object in the beam.
4. **Whether the `0x12` mode setting survives a power cycle** — the firmware re-sends it
   on every boot because it almost certainly does not.
5. **`OT2` in debug mode** — almost certainly reflects an internal algorithm that is not
   running. Do not use it as a cross-check without verifying.

---

## 11. Suggested next steps

1. ~~Confirm framing~~ — done: 1288 B, `sync=0`, cells are `uint32` (§3).
2. **Sanity-check every session** with `sanity_check.py` (§7) before trusting it.
3. **Confirm the DC bin** with the toward/away walk in §3 — before any velocity feature.
4. Record the empty-room baseline at the **final mounting height**; gates 0–1 behave
   differently once the antenna has a real look-down geometry instead of a desk.
5. Record the missing classes — there is no cat data yet, so nothing about the actual
   problem can be concluded until there is.
6. Do a known-speed walk to calibrate the Doppler axis in m/s.
7. Record the scenario matrix in §4 with live labels, several separate runs per class.
8. Run `train_baseline.py --cv run`. If separable → a small CNN over the 20×16 grid
   (the 2-D structure suits a CNN, and it stays small enough for on-device inference).
9. If *not* separable, the amplitude-only ceiling has been reached and the remaining
   lever is geometry (mounting height / look-down angle), not signal processing.
