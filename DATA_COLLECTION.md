# SHART: Data Collection (Debug mode)

How to record radar data for the cat / human / empty classifier.

**Pipeline:** HMMD radar (Debug mode) → ESP32 bridge → `debug_capture.py` (one file per recording) → `train_classifier.py`

---

## 1. Setup (once per session)

1. Wire the sensor as in the milestone (3V3, GND, sensor TX → GPIO16, sensor RX → GPIO17).
2. In the Arduino IDE, upload **`debugmode_test/debugmode_test.ino`** (board: *ESP32 Dev Module*).
3. **Close the Arduino Serial Monitor.** Only one program can use the port at a time.
4. Open the VS Code terminal in the project folder (`catdetector/`).
5. Find the port if needed:
   ```
   python python/debug_capture.py --list-ports
   ```
   On Windows it looks like `COM3`; on Linux, `/dev/ttyUSB0`.

Python packages needed: `pyserial numpy matplotlib pandas scikit-learn`.

---

## 2. Recording command

Run **one command per recording**, one at a time:

```
python python/debug_capture.py --port COM3 --seconds 10 --name human_walk
```

- It records for `--seconds` and **stops by itself**. Ctrl+C stops early, and the data is still saved.
- Each run creates a new numbered set of files in `data/debug/`. Nothing is overwritten:

  | File | Content |
  |---|---|
  | `human_walk_01.bin` | raw bytes from the sensor |
  | `human_walk_01.json` | port, duration, date |
  | `human_walk_01.npy` | decoded range-Doppler maps (frames × 20 Doppler × 16 gates), **used for training** |
  | `human_walk_01.png` | plots: range-Doppler map, range vs time, Doppler vs time |

- Add `--show` to open the plot window after recording.

### Naming rule (important)

The **first word of `--name` is the class label** used by the classifier:

| Label | Use when |
|---|---|
| `empty_...` | nobody in front of the sensor |
| `human_...` | only a person |
| `cat_...` | only the cat |
| `both_...` | person and cat together |

The rest of the name describes the scenario, e.g. `human_walk_2m`, `cat_sit`, `human_crouch`.
**One scenario per recording. Don't mix.**

---

## 3. First check (do this before collecting everything)

The Debug-mode format is only partly documented, so check it once:

```
python python/debug_capture.py --port COM3 --seconds 10 --name human_test --show
```

Move a hand or walk toward the sensor during the 10 s. Then check the printed output:

- `Sensor acknowledged the mode command (OK)`
- `Payload length: 1280 bytes (docs expect ... 1280)`
- `Decoded N range-Doppler maps`
- In the plot, *Range vs time* shows the movement.

If any of these look wrong, **send the full printed text** so the decoder can be fixed before collecting more data.
Delete the `human_test_*` files afterwards, or rename them. Only `empty/human/cat/both` names are used for training.

---

## 4. Recording plan

Keep the **sensor in the same position and height for ALL recordings**, including the empty ones.
The empty recordings are used to remove the background (walls and furniture), so they must match.

| Name | What to do | Recordings |
|---|---|---|
| `empty` | Room with nobody in front of the sensor | 5+ |
| `human_walk` | Walk from ~4 m straight toward the sensor | 5+ |
| `human_pass` | Walk sideways across, ~1.5 m from the sensor | 5+ |
| `human_stand` | Stand still ~1 m from the sensor | 3+ |
| `human_crouch` | Crouch or crawl toward the sensor (hard case, cat-like height) | 3+ |
| `cat_walk` | Cat walks toward the sensor or door | 5+ |
| `cat_pass` | Cat walks sideways across | 3+ |
| `cat_sit` | Cat sits near the door | 3+ |
| `both_walk` | Person and cat together | 3+ |

- The classifier needs **at least 2 recordings per class**. More is better (aim for 5–10).
- You can do all the human and empty recordings first, then the cat sessions later. The code doesn't change.
- Optional distance variations in the name: `human_walk_1m`, `human_walk_3m`. The label is still `human`.

### Tips
- **Film each recording with a phone** (ground truth for the report and demo).
- Write each file name and what happened on a sheet (e.g. "cat_walk_03: cat stopped halfway").
- Start the command, then start the movement. 10 s is usually enough.
- **Bad recording?** Delete all four files with that name (`.bin`, `.json`, `.npy`, `.png`).

---

## 5. Train the classifier

When you have recordings of at least 2 classes:

```
python python/train_classifier.py
```

It uses every `.npy` file in `data/debug/`. Results go to `results/`:

| File | Content |
|---|---|
| `summary.txt` | accuracy and per-class precision/recall for each model |
| `confusion_*.png` | confusion matrices (baseline vs Random Forest) |
| `class_average_maps.png` | average range-Doppler map per class |
| `feature_importance.png` | which features matter most |
| `window_features.csv` | features per 1 s window (for extra plots) |
| `model.joblib` | trained model (for a live demo later) |

Evaluation is split **by recording**: a recording is never used for training and testing at the same time.

---

## 6. Troubleshooting

| Message | Fix |
|---|---|
| `Could not open COM3` | Close the Arduino Serial Monitor, or check the port with `--list-ports` |
| `0 bytes received` | Check that `debugmode_test.ino` is uploaded, the port is right and the wires are firm (TX/RX crossed) |
| `still in REPORT / NORMAL mode` | Sensor RX → GPIO17 wire is loose. Run again |
| `Payload is not a multiple of ...` | Format differs from the docs. Send the printed output |

## 7. Going back to Report mode

Upload `catdetector.ino` again. It switches the sensor back to Report mode at startup.
