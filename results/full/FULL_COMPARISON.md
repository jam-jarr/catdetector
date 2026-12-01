# Full comparison: 4 feature sets × 4 models × 3 questions

Produced by `python tools/evaluate.py --full --out results/full` (run on 2026-11-30, ~48 min).
The raw output is in `results/full/evaluation_summary.txt` and `results/full/run_log.txt`. The method is described in `results/EVALUATION_METHOD.md`.

**Same data and protocol as the quick run:**
- 8 recordings, 626 windows of ~2.1 s (empty 371, human 114, cat 141)
- leave-one-recording-out cross-validation: every prediction is on a recording the model never saw
- **main score: balanced accuracy.** Chance is 0.33 for the 3-class question and 0.50 for the two binary questions.

**What was compared:**

| Feature sets | Models |
|---|---|
| **cells, drop gates 0-1**: mean + std of every map cell, closest 2 range gates removed (560 features; same as `train_baseline.py`) | **logreg**: logistic regression |
| **cells, drop gate 0 only**: same, keeps gate 1 (600 features) | **rf**: random forest (300 trees) |
| **cells, all gates**: same, keeps every gate (640 features) | **gboost**: gradient boosting (60 iterations, 15 leaves) |
| **physics**: energy per distance, moving energy per distance, speed profile (88 features) | **svm**: support vector machine (RBF kernel) |

---

## 1. Balanced accuracy for every configuration

### Question 1: empty / human / cat (chance = 0.33)

| features \ model | logreg | rf | gboost | svm |
|---|---|---|---|---|
| cells, drop gates 0-1 | 0.499 | 0.502 | 0.482 | 0.493 |
| cells, drop gate 0 only | 0.513 | 0.488 | 0.461 | 0.505 |
| cells, all gates | 0.496 | 0.487 | 0.459 | 0.495 |
| **physics** | **0.526** | 0.520 | **0.526** | 0.488 |

Range over all 16 configurations: **0.459 – 0.526**.

### Question 2: empty vs occupied (chance = 0.50)

| features \ model | logreg | rf | gboost | svm |
|---|---|---|---|---|
| cells, drop gates 0-1 | 0.655 | 0.673 | 0.692 | **0.702** |
| cells, drop gate 0 only | 0.652 | 0.659 | 0.648 | 0.678 |
| cells, all gates | 0.634 | 0.649 | 0.641 | 0.673 |
| physics | 0.653 | 0.687 | 0.685 | 0.666 |

Range: **0.634 – 0.702**.

### Question 3: cat vs human (chance = 0.50)

| features \ model | logreg | rf | gboost | svm |
|---|---|---|---|---|
| cells, drop gates 0-1 | 0.617 | 0.600 | 0.546 | 0.573 |
| cells, drop gate 0 only | 0.629 | 0.575 | 0.573 | 0.571 |
| cells, all gates | 0.625 | 0.560 | 0.577 | 0.563 |
| **physics** | **0.649** | 0.594 | 0.641 | 0.588 |

Range: **0.546 – 0.649**.

---

## 2. Best configuration per question

| Question | Best configuration | Balanced accuracy | Chance | Quick run (physics + rf) |
|---|---|---|---|---|
| empty / human / cat | physics + gboost (tied with physics + logreg) | **0.526** | 0.33 | 0.520 |
| empty vs occupied | cells, drop gates 0-1 + svm | **0.702** | 0.50 | 0.687 |
| cat vs human | physics + logreg | **0.649** | 0.50 | 0.594 (cells + rf: 0.600) |

### 3-class, physics + gboost (balanced accuracy 0.526, accuracy 0.59)

|  | precision | recall | F1 | windows |
|---|---|---|---|---|
| empty | 0.75 | 0.71 | 0.73 | 371 |
| human | 0.53 | 0.68 | 0.60 | 114 |
| cat | 0.20 | **0.18** | 0.19 | 141 |

| true \ predicted | empty | human | cat |
|---|---|---|---|
| **empty** | 263 | 30 | 78 |
| **human** | 9 | 78 | 27 |
| **cat** | 77 | 38 | 26 |

- Only 9 of 114 human windows (8%) were mistaken for empty.
- 77 of 141 cat windows (55%) were predicted **empty**.
- 78 of 371 empty windows (21%) were predicted **cat**.

### Empty vs occupied, cells (drop 0-1) + svm (balanced accuracy 0.702, accuracy 0.72)

|  | precision | recall | F1 |
|---|---|---|---|
| empty | 0.75 | 0.80 | 0.77 |
| occupied | 0.68 | 0.60 | 0.64 |

| true \ predicted | empty | occupied |
|---|---|---|
| **empty** | 297 | 74 |
| **occupied** | 101 | 154 |

### Cat vs human, physics + logreg (balanced accuracy 0.649, accuracy 0.64)

|  | precision | recall | F1 |
|---|---|---|---|
| human | 0.58 | 0.74 | 0.65 |
| cat | 0.72 | 0.56 | 0.63 |

| true \ predicted | human | cat |
|---|---|---|
| **human** | 84 | 30 |
| **cat** | 62 | 79 |

Figures for these best configurations: `results/full/confusion_matrices.png`. The class maps and range profiles in `results/full/` are the same data as in `results/`.

---

## 3. What the full comparison shows

1. **The answer does not change: the radar can PARTLY tell the classes apart.** Every one of the 48 configurations is above chance, and none is reliable. The best scores are 0.53 (3-class), 0.70 (empty vs occupied) and 0.65 (cat vs human).
2. **The choice of model matters little.** Within each question, all 16 configurations fall in a narrow band (about 0.07 wide). With this dataset size, differences of ~0.05 are within noise: the cat-vs-human score is based on 255 windows, so its uncertainty is roughly ±0.06.
3. **Simple models are as good as complex ones.** Logistic regression is the best or near-best for 3-class and cat vs human. More complex models (gradient boosting, SVM) did not help, which points to a limit in the data and signal, not in model capacity.
4. **The compact physics features are the most consistent.** With 88 interpretable features they give the best result for 3-class and cat vs human, and they match the 560–640 cell features elsewhere.
5. **Keeping the gates closest to the sensor did not help.** Keeping gate 1 (or all gates) gave no consistent improvement and was slightly worse for most models. The antenna-leakage gates add noise rather than useful information.
6. **The cat is still the problem.** Even the best 3-class model recognises only 18% of cat windows, and 55% of cat windows look like an empty room. This matches the figures, where the cat's energy profile is almost identical to the empty scene.
7. **Cat vs human improves a little with the right setup** (0.60 → 0.65 with physics features + logistic regression), but the cat recall is still only 0.56.

## 4. Caveats

- **Picking the best of 16 configurations is slightly optimistic.** The "best" numbers are the top of 16 tries on the same data, so the realistic expectation is a bit lower, closer to the middle of each table.
- Small dataset: 8 recordings, only ~2.5 min of cat.
- Gradient boosting was run with a reduced setting (60 iterations, 15 leaves) to keep the run time reasonable. With ~600 windows, more iterations are unlikely to change the conclusion.
- One room, one mounting position (ceiling, next to the door).

## 5. One-line conclusion for the presentation

> Across 4 feature sets and 4 classifiers, the ceiling-mounted 24 GHz radar reaches at best 0.53 (empty/human/cat), 0.70 (empty vs occupied) and 0.65 (cat vs human) balanced accuracy. Humans are detected, but the cat is mostly indistinguishable from an empty room, and changing the model does not fix that: the limit is the signal, not the classifier.
