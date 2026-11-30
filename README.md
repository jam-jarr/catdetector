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

## 3. STEP 0 — verify the frame format before you trust any data

> **This is the most important step and it cannot be skipped.**
> The vendor wiki specifies the debug frame as `AA BF 10 14` + 1280 payload bytes +
> `FD FC FB FA` (1288 total) but it does **not** say whether the 4-byte cells are
> `float32` or `uint32`, and it gives no length field. The firmware assumes the wiki
> layout. A mis-assumption looks like *zero rows captured*, not like bad data.

Open the serial monitor at 921600 and send **`x`** (raw passthrough). You will get:

```
#RAW 12345678 AA BF 10 14 39 8C 2F 3B ...
```

Now check three things:

1. **Header** — does every frame start `AA BF 10 14`?
2. **Frame spacing** — count bytes between consecutive `AA BF 10 14`. If it is 1288,
   the wiki layout is right. If it is something else, tell me the number — the
   parser's `DBG_FRAME_SZ` needs to change.
3. **Tail** — do the 4 bytes before the next header read `FD FC FB FA`?

Then send **`d`** to switch to parsed debug mode. If you get CSV rows, you are good.
If you get `#STALL ... tail=<hex>` lines instead, the framing is wrong; the hex tail
shows the last 64 bytes so you can see what the real structure looks like.

### Cell type (`float32` vs `uint32`)

Default is `float32`. Send **`v`** to toggle to `uint32` and compare, or just look at
the raw hex:

- `float32` small powers look like `39 8C 2F 3B` → ~2.7e-4, exponents in the `3A`–`3F`
  range in the top byte.
- `uint32` small counts look like `00 00 00 00`, `0A 00 00 00` (tiny integers).

The `#SCHEMA` line records which interpretation produced the file (`cells=f32` or
`cells=u32`), and `capture.py` puts it in the column header for you.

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

## 5. Bandwidth budget — why debug mode is tight

| | Report mode | Debug mode |
|---|---|---|
| Payload per frame | 45 B | 1,288 B |
| On the wire @ ~10 Hz | 450 B/s | 12,880 B/s |
| Radar link capacity @ 115200 | 11,520 B/s | 11,520 B/s |
| Utilisation | 3.9% | **112%** |
| CSV text (320 cells, `%.4g`) | ~200 B | ~3,000 B |
| CSV @ ~9 Hz | ~1.8 kB/s | **~27 kB/s** |
| Log link capacity @ 921600 | 92 kB/s | 92 kB/s |

Two consequences, both of them hardware facts rather than bugs:

1. **The radar link cannot carry 10 Hz of debug frames at 115200.** Expect roughly 10%
   frame loss, and possibly more. Watch `#STAT ... sync=<n>` — `sync` counts frames
   discarded on a bad tail, i.e. bytes lost to overrun. `ok` is valid frames received.
   The `frame` column is a monotonic counter of *received* frames, so gaps in it are
   real drops and you can detect them in analysis.
2. **The log link must run at ≥460800.** At 921600 the CSV stream uses about 30% of the
   link. If you want to be safe, use the stride keys (`2`…`9`) to log every Nth frame.

If drop rate turns out to be unacceptable for training, the options are: log only
every 2nd frame (halves the CSV, does nothing for the radar link), or accept it — a
10% random frame drop does not hurt a windowed classifier much.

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
- `d<bin>g<gate>` — one RDMAP cell. `bin` 0–19 is Doppler, `gate` 0–15 is range.
  Gate length is 0.70 m, so gate *g* is roughly *g* × 0.7 m. Bin ordering and
  velocity scaling are unverified — see §8.

### Report mode (`--` press `r`; `#SCHEMA ... mode=report`)

```
ts_us, epoch_us, frame, label, presence, dist_cm, e00, e01, ... e15
```

`presence` is the module's own decision, `dist_cm` its own distance estimate, `e00`–`e15`
are the per-gate energies. This mode is useful as free ground truth to check your model
against, and it is the only mode where the built-in detector's answer is available per
frame.

---

## 7. Training a baseline

```bash
python3 tools/train_baseline.py captures/*.csv --window 10 --model logreg
```

Per 10-frame (~1 s) window it computes temporal **mean** and **std** for each of the 320
cells → 640 features, then trains a logistic regression with a **time-ordered** split.
The point is to answer one question: *is there separable structure here at all?*

If accuracy is near chance for cat-vs-human, do not add model capacity — go back and
check mounting geometry and whether normalisation is destroying the amplitude
information. If it is high but the confusion matrix shows cat↔human swaps, that is the
expected failure mode and micro-Doppler features are the fix.

Offline annotation by timestamp (no live labelling) is supported — pass
`--labels labels.csv` where the CSV has `start_us,end_us,label` columns.

---

## 8. Known unknowns (from the vendor documentation)

These are flagged deliberately. The spec sheet is thin in exactly the places that
matter, so treat each as a measurement task, not a bug report:

1. **Cell type in the RDMAP** — "4 (square of the amplitude)" is ambiguous. Toggle with `v`.
2. **Debug frame rate** — the wiki says 100 ms refresh but that is stated for normal
   mode. If debug mode streams slower, the link is fine; if it streams faster, drops scale up.
3. **Doppler axis calibration** — nothing states the chirp repetition interval, so the
   velocity scale of bins 0–19 is unknown. Fit it once by walking at a measured speed
   parallel to the sensor and watching which bin lights up. Until then, treat bins as
   ordinal, not physical m/s.
4. **Bin 9/10 or 0/19 ordering** — FFT output may be fftshifted (negative velocities
   first) or not. A known-speed test tells you immediately, and it decides whether bins
   are symmetric about a centre bin or about bin 0.
5. **Whether energies are AGC-normalised or noise-floor-subtracted** — if so, absolute
   amplitude carries no RCS information and you must rely on structure rather than
   magnitude. Compare an empty room against a static object to find out.
6. **Whether the `0x12` mode setting survives a power cycle** — the firmware re-sends it
   on every boot because it almost certainly does not.
7. **`OT2` in debug mode** — almost certainly reflects an internal algorithm that is not
   running. Do not use it as a cross-check without verifying.

---

## 9. Suggested next steps

1. Flash, send `x`, confirm the 1288-byte framing (§3). **Do this first.**
2. Record the empty-room baseline and confirm noise floor behaviour.
3. Do a known-speed walk to calibrate the Doppler axis.
4. Record the scenario matrix in §4 with live labels.
5. Run `train_baseline.py`. If separable → move on to a small CNN over the 20×16 grid
   (the 2-D structure is exactly what a CNN is good at, and it is small enough for
   on-device inference later if you want it).
6. If *not* separable, the amplitude-only ceiling has been reached and the remaining
   lever is geometry (mounting height / look-down angle), not signal processing.
