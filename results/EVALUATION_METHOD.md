# How `evaluation_summary.txt` was produced

This document explains the method behind `results/evaluation_summary.txt`: which data was used, how it was processed, what was compared, and how the numbers were computed.

All of it is done by one script, **`tools/evaluate.py`**:

```
python tools/evaluate.py          # default (quick): Random Forest, 2 feature sets
python tools/evaluate.py --full   # all 4 feature sets x 4 models (slow, ~45+ min)
```

---

## 1. Goal

The project is a feasibility study. The evaluation answers one question:

> Can the HMMD 24 GHz radar, mounted on the ceiling next to a door, tell apart an **EMPTY** scene, a **HUMAN** and a **CAT**?

That question is split into four separate tasks (Section 6). "Can it tell all three apart?", "is anyone there?", "can it see a person?" and "is it the cat?" can have very different answers.

---

## 2. Input data

- **Source:** every CSV in `tools/captures/` and `tools/captures/prev/` (8 recordings, 3,575 frames, ~13.6 min).
- **One row = one radar frame:** a full range-Doppler map of **20 Doppler bins × 16 range gates = 320 values** (uint32 squared amplitudes), plus a timestamp and a label.
- **Frame rate:** 4.73 frames/s (one frame every ~211 ms).
- **Labels** (from key presses while recording): `1` = empty, `2` = human, `3` = cat. Label `0` (unlabeled / transition) and `4` (human + cat, only 8 frames) are not used.

---

## 3. Processing pipeline (functions in `tools/evaluate.py`)

| Step | Function | What it does |
|---|---|---|
| 1. Load | `load_capture(path)` | Reads one CSV. Finds the 320 cell columns, both in the current format (`d<bin>g<gate>`) and the older format (`c000`…`c319`, same order). Rows with the wrong number of fields are skipped. Returns the maps as an array of shape (frames, 20, 16), the labels and the timestamps (`epoch_us`). |
| 2. Split on gaps | `segments(epoch)` | Splits a recording where frames are missing (time gap > 4× the median frame period), so a window never spans a gap. |
| 3. Windows | `make_windows(files, window=10, hop=5)` | Cuts each segment into windows of **10 frames (~2.1 s)**, moving **5 frames (~1.06 s)** each time (50% overlap). A window is kept **only if all 10 frames have the same label** (1, 2 or 3). Each window remembers which recording it came from. Result: **626 windows: empty 371, human 114, cat 141.** |
| 4. Zero-velocity bin | in `main()` | Finds the Doppler bin of static objects: the bin with the most energy in the empty windows (gates 2–15). Result: **bin 10**. |
| 5. Features | `feat_cells()`, `feat_physics()` | Turn each window (10 × 20 × 16 values) into one feature vector (Section 4). |
| 6. Models | `make_models()` | Builds the classifiers (Section 5). |
| 7. Evaluation | `leave_one_recording_out()` | Cross-validation by recording (Section 6). |
| 8. Plots | `save_plots()` | Saves the figures (Section 8). |

---

## 4. Feature sets compared

### A. Cell features: `feat_cells(W, drop_gates)`
The same features as `tools/train_baseline.py`:
1. Remove the chosen range gates. The default drops gates 0–1, which are dominated by TX/RX antenna coupling (72% of the energy in an empty scene).
2. Apply `log(1 + value)` to compress the large range of the raw values (0 to ~30,000).
3. For every remaining cell (14 gates × 20 bins = 280 cells), compute over the 10 frames:
   - the **mean**: where and how strong the reflection is
   - the **standard deviation**: how much it changes, i.e. movement

→ **560 features** per window.

### B. Physics features: `feat_physics(W, dc)`
A small set of 88 features chosen to match what the radar physically measures:

| Features | Count | Meaning |
|---|---|---|
| Energy per range gate (sum over all Doppler bins), mean over time | 16 | Height profile seen from the ceiling: where the target is and how strongly it reflects |
| Same, standard deviation over time | 16 | How much each distance changes |
| **Moving** energy per range gate (zero-velocity bins 9–11 removed), mean | 16 | Reflection from things that move, without static furniture/walls |
| Doppler profile (sum over gates 2–15), mean over time | 20 | Velocity distribution of the scene |
| Doppler profile, standard deviation over time | 20 | How the velocity distribution changes (micro-Doppler) |

All energies use `log(1 + value)`.

### Extra variants (only with `--full`)
- Cell features keeping gate 1 (drop gate 0 only).
- Cell features keeping all gates.

---

## 5. Models compared

| Name | Model (scikit-learn) | Settings | Used in |
|---|---|---|---|
| `rf` | Random Forest | 300 trees, min. 2 samples per leaf, balanced class weights | default and `--full` |
| `logreg` | Logistic regression | features standardised, C = 0.1, balanced class weights | `--full` only |
| `gboost` | Histogram gradient boosting | 60 iterations, learning rate 0.1, max. 15 leaves per tree, balanced class weights | `--full` only |
| `svm` | Support vector machine (RBF kernel) | features standardised, C = 1, balanced class weights | `--full` only |

**Balanced class weights** make mistakes on small classes (cat, human) count as much as mistakes on the large class (empty).

`results/evaluation_summary.txt` was produced with the **default run**: Random Forest × the two main feature sets (cell features with gates 0–1 dropped, and physics features), on the four tasks of Section 6.

The **full run** (`--full`, all 4 feature sets × 4 models) is in `results/full/`, summarised in `results/full/FULL_COMPARISON.md`. It was run with an **earlier task list**: 3-class, empty vs occupied and cat vs human. It does **not** include *empty vs human* or *cat vs not-cat*.

---

## 6. Evaluation protocol

### Leave-one-recording-out cross-validation: `leave_one_recording_out()`
For each of the 8 recordings:
1. **Train** a new model on the windows of the other 7 recordings.
2. **Predict** every window of the held-out recording.

The predictions from all 8 rounds are combined and scored together.

**Why this way:**
- **No leakage.** Neighbouring windows overlap by 50% and come from the same moment, so a random split would put nearly identical windows in train and test and give inflated scores. Here, every prediction is on a recording the model has never seen.
- **Every class is in training.** Each class appears in several recordings, so each training set contains all classes. (The 70/30 split in `train_baseline.py` could leave a class only in the test set.)
- **Closer to real use:** a deployed system always meets new sessions it was not trained on.

### The four tasks
| Task | Windows used | Classes | Question it answers |
|---|---|---|---|
| **3-class** | all 626 | empty / human / cat | Can it tell all three apart? |
| **empty vs occupied** | all 626 | empty vs occupied (human and cat merged) | Is anyone there? |
| **empty vs human** | 485 (empty + human only) | empty / human | Can it see a person? |
| **cat vs not-cat** | all 626 | cat vs not-cat (empty and human merged) | Is it the cat? This is the question a pet door needs. |

In the merged tasks the classes are unbalanced: *empty vs occupied* has 371 empty and 255 occupied windows, and *cat vs not-cat* has 141 cat and 485 not-cat windows. Plain accuracy is then misleading. For example, always answering "not-cat" would already score 77% accuracy. **Balanced accuracy** is the metric to read.

---

## 7. Metrics and how to read the summary

| Metric | Meaning |
|---|---|
| **Balanced accuracy** (`bal.acc`) | Average of the recall of each class. **Main metric**, because the classes have different sizes. Chance level = 1 / number of classes (0.33 for 3-class, 0.50 for the binary tasks). |
| **Macro F1** (`macroF1`) | Average F1-score over the classes (balance of precision and recall). |
| **Recall per class** | Share of the windows of that class that were predicted correctly. |
| **Precision per class** | Of the windows predicted as that class, the share that were correct. |
| **Confusion matrix** | Rows = true class, columns = predicted class. The diagonal holds the correct predictions. |

**Structure of `evaluation_summary.txt`:**
1. One block per task (`=== task (chance level) ===`), with **one line per feature set × model** showing balanced accuracy, macro F1 and recall per class.
2. One `--- BEST for <task>` block per task: the configuration with the **highest balanced accuracy** for that task, with its full classification report (precision, recall, F1, support = number of windows) and confusion matrix.

---

## 8. Output files

| File | Content |
|---|---|
| `results/evaluation_summary.txt` | All scores and the best-configuration reports for the four tasks |
| `results/confusion_matrices.png` | Confusion matrices of the best configuration of each of the four tasks |
| `results/avg_map_per_class.png` | Average range-Doppler map (log scale) for empty, human and cat |
| `results/range_profile_per_class.png` | Energy per distance from the sensor for each class (mean ± std): all velocities, and moving energy only |
| `results/presentation_brief.txt` | The results written up for the presentation |
| `results/full/` | Output of the full run (`--full`, earlier task list) and its write-up `FULL_COMPARISON.md` |

---

## 9. Notes and caveats

- The zero-velocity bin (bin 10) is estimated from the empty windows of all recordings. It only decides which three Doppler bins count as "static" in the physics features, and it is not used to train the classifier.
- Results depend on label quality: if the cat left the radar beam while the "cat" label was still active, those windows look like an empty scene.
- The dataset is small (8 recordings, 141 cat windows), so the scores have noticeable uncertainty.
- All results are for one room and one mounting position (ceiling, next to the door).
