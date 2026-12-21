# Student Risk Predictor

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%3E%3D1.3-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/tests-15%20passing-brightgreen)

An interpretable machine-learning demo that estimates whether a student may
need support, from seven study-related features — with a probability, a risk
band, the top factors behind each score, and transparent rule-based support
suggestions. Original application code by **Ammar Studio** (AI engineering
student, Egypt), built on [scikit-learn](https://github.com/scikit-learn/scikit-learn).

[LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) ·
[GitHub](https://github.com/marbdalftah72-spec)

> **Honest scope — read this first.** The training data is *synthetic*,
> generated in [`student_risk/data.py`](student_risk/data.py) with a fixed
> seed so anyone can run and test the project without real student records.
> Every metric in this README describes performance on that synthetic data
> only. It is **not** a real-world academic result, and this model must not
> be used to make decisions about real students without real, consented
> data, proper validation, and human oversight.

## Table of contents

- [Why this design](#why-this-design)
- [How it works](#how-it-works)
- [Features](#features)
- [Results (synthetic data)](#results-synthetic-data-seed-42)
- [Quickstart](#quickstart)
- [CLI reference](#cli-reference)
- [Python API](#python-api)
- [Sample output](#sample-output)
- [Tests](#tests)
- [Project layout](#project-layout)
- [Limitations & ethics](#limitations--ethics)
- [What I learned](#what-i-learned)
- [Roadmap](#roadmap)
- [Attribution & license](#attribution--license)

## Why this design

Student-support triage is a setting where *explainability beats raw power*:
an advisor needs to know **why** a student was flagged, and a wrong flag has
a human cost. So this project deliberately chooses:

- **Logistic regression** over a black-box model — its standardized
  coefficients are directly readable, and every prediction can be decomposed
  into per-feature contributions.
- **Recall over precision** — for offering support, missing a struggling
  student (false negative) is worse than offering help to a student who
  turns out fine (false positive). `class_weight="balanced"` reflects that.
- **Rule-based suggestions kept separate from the model** — the tips
  ("attendance below 75% — agree a catch-up plan") are transparent rules,
  never disguised as model output.
- **Strict input validation** — missing, non-numeric, boolean, non-finite,
  or out-of-range values are rejected with a clear error instead of being
  silently imputed or clipped.

## How it works

```mermaid
flowchart LR
    A["Synthetic data generator<br/>student_risk/data.py<br/>seed 42, n=1200"] --> B["Stratified split<br/>900 train / 300 test"]
    B --> C["Pipeline<br/>StandardScaler →<br/>LogisticRegression<br/>(class_weight=balanced)"]
    C --> D["Held-out metrics<br/>accuracy · precision · recall<br/>F1 · ROC-AUC · confusion matrix"]
    C --> E["predict_one()<br/>probability + risk band<br/>+ top factors"]
    E --> F["Rule-based<br/>support suggestions<br/>(separate from model)"]
```

Key implementation points:

- Preprocessing lives **inside** the scikit-learn `Pipeline`, so the scaler
  is fitted on training data only and can never leak into prediction.
- The synthetic labels come from a documented latent score: fixed
  common-sense weights (more attendance / study / completion / GPA / sleep
  lowers risk; longer commute and more missed deadlines raise it) plus
  Gaussian noise. The model has to recover that signal from the features —
  the weights are not handed to it.
- Risk bands: `low` < 0.35 ≤ `medium` < 0.65 ≤ `high`. The `at_risk`
  boolean uses the standard 0.5 probability threshold.
- Per-student explanations are the largest standardized coefficient
  contributions (`coef × standardized value`), so they are exact for this
  linear model — not an approximation like SHAP values for a black box.

## Features

| Feature | Range | Meaning |
|---|---|---|
| `attendance_rate` | 0–1 | Share of sessions attended |
| `study_hours_week` | 0–40 | Self-reported study hours per week |
| `assignment_completion` | 0–1 | Share of assignments submitted |
| `previous_gpa` | 0–4 | Previous term GPA |
| `sleep_hours` | 3–12 | Average sleep per night |
| `commute_minutes` | 0–180 | One-way commute |
| `missed_deadlines` | 0–20 | Deadlines missed this term |

## Results (synthetic data, seed 42)

1,200 generated students, stratified 900 train / 300 held-out test,
25.0% at-risk in the test split. Verified by running `python main.py`
(Python 3.12.3, scikit-learn 1.10.0):

| Metric | Value |
|---|---|
| Accuracy | 0.8233 |
| Precision | 0.6146 |
| Recall | 0.7867 |
| F1 | 0.6901 |
| ROC-AUC | 0.9015 |
| Confusion matrix | TN 188 · FP 37 · FN 16 · TP 59 |

Reading the confusion matrix honestly: of 75 truly at-risk students in the
synthetic test set, the model catches 59 and misses 16; it also flags 37
students who were not at risk. That trade-off is the deliberate
recall-over-precision choice described above — and on synthetic data it
proves only that the pipeline learns the generated signal, nothing about
real students.

Standardized coefficients from the same run (positive = raises risk):

| Feature | Coefficient |
|---|---|
| `missed_deadlines` | +1.5059 |
| `commute_minutes` | +0.6559 |
| `sleep_hours` | −0.4515 |
| `assignment_completion` | −0.7508 |
| `attendance_rate` | −0.8490 |
| `previous_gpa` | −1.1822 |
| `study_hours_week` | −1.3296 |

All seven directions match the common-sense directions built into the data
generator, which the test suite also asserts for the three strongest
signals.

Example students scored by the demo: engaged → probability 0.0003 (`low`),
borderline → 0.8634 (`high`), struggling → ≈1.0000 (`high`), long-commute
example in the CSV → 0.2507 (`low`, with the commute rule still flagged).
Note the borderline case: the model says `high` while no rule-based flag
fires — a good reminder that the model score and the rules are independent
signals, and neither one alone should drive a decision about a person.
Probabilities are rounded to 4 decimals, so `1.0000` means "≥ 0.99995",
not certainty.

## Quickstart

Requires Python 3.x and scikit-learn ≥ 1.3 (the only dependency).

```bash
git clone https://github.com/marbdalftah72-spec/student-risk-predictor.git
cd student-risk-predictor

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                   # demo: metrics, coefficients, 3 examples
```

## CLI reference

| Command | What it does |
|---|---|
| `python main.py` / `python main.py demo` | Train on synthetic data; print metrics, coefficients, and 3 example students |
| `python main.py train [--n N] [--seed S] [--metrics-out FILE] [--model-out FILE]` | Train and report held-out metrics; optionally save metrics JSON and the model (pickle) |
| `python main.py predict --attendance-rate … --study-hours-week … --assignment-completion … --previous-gpa … --sleep-hours … --commute-minutes … --missed-deadlines …` | Score one student; prints JSON |
| `python main.py predict-csv examples/sample_students.csv` | Score every row of a CSV (must contain the 7 feature columns; optional `name` column) |

Invalid input (missing CSV columns, out-of-range values, missing files)
exits with code 2 and a clear `error: …` message on stderr.

```bash
python main.py train --metrics-out metrics.json --model-out model.pkl

python main.py predict --attendance-rate 0.55 --study-hours-week 3 \
    --assignment-completion 0.4 --previous-gpa 1.8 --sleep-hours 5.5 \
    --commute-minutes 80 --missed-deadlines 5

python main.py predict-csv examples/sample_students.csv
```

> ⚠️ The saved model is a Python pickle. Only load model files you trust —
> unpickling untrusted files can execute arbitrary code.

## Python API

```python
from student_risk import train_model

model = train_model()            # n=1200 synthetic students, seed=42
print(model.metrics)             # held-out metrics dict
print(model.coefficients())      # standardized coefficients

result = model.predict_one({
    "attendance_rate": 0.55,
    "study_hours_week": 3,
    "assignment_completion": 0.4,
    "previous_gpa": 1.8,
    "sleep_hours": 5.5,
    "commute_minutes": 80,
    "missed_deadlines": 5,
})
# {
#   "at_risk": True,
#   "probability": 1.0,          # rounded to 4 decimals
#   "risk_band": "high",
#   "recommendations": [...],    # transparent rules, not model output
#   "top_factors": [...],        # largest coefficient contributions
# }

model.predict_many([student_a, student_b])   # batch scoring
model.save("model.pkl")                      # pickle (trusted files only)
```

A complete runnable version — including the validation-error demo — is in
[`examples/api_usage.py`](examples/api_usage.py):

```bash
python examples/api_usage.py
```

## Sample output

Actual output of `python main.py` (abridged):

```text
Student Risk Predictor (synthetic data demo)
{
  "dataset": "synthetic (generated in student_risk/data.py)",
  "n_total": 1200,
  "n_train": 900,
  "n_test": 300,
  "positive_rate_test": 0.25,
  "accuracy": 0.8233,
  "precision": 0.6146,
  "recall": 0.7867,
  "f1": 0.6901,
  "roc_auc": 0.9015,
  "confusion_matrix": { "tn": 188, "fp": 37, "fn": 16, "tp": 59 }
}

Standardized coefficients (positive = raises risk):
  attendance_rate          -0.8490
  study_hours_week         -1.3296
  assignment_completion    -0.7508
  previous_gpa             -1.1822
  sleep_hours              -0.4515
  commute_minutes          +0.6559
  missed_deadlines         +1.5059

Example A (engaged)
  at_risk=False  probability=0.0003  band=low
  top factors: missed_deadlines (lowers risk, -1.648), previous_gpa (lowers risk, -1.605), study_hours_week (lowers risk, -1.321)
  - No rule-based flags; keep monitoring each term.

Example B (borderline)
  at_risk=True  probability=0.8634  band=high
  top factors: study_hours_week (raises risk, +0.792), previous_gpa (raises risk, +0.620), assignment_completion (raises risk, +0.619)
  - No rule-based flags; keep monitoring each term.

Example C (struggling)
  at_risk=True  probability=1.0000  band=high
  top factors: missed_deadlines (raises risk, +4.009), previous_gpa (raises risk, +2.622), assignment_completion (raises risk, +2.517)
  - Attendance is below 75% — agree a catch-up / attendance plan.
  - Assignment completion is low — break work into weekly checkpoints.
  ... (7 rule-based suggestions in total)
```

## Tests

15 unit tests, standard-library `unittest` only (no extra test dependency),
all passing:

```bash
python -m unittest discover -s tests -v
# Ran 15 tests in 0.320s — OK
```

They cover deterministic data generation, input validation (missing /
out-of-range / non-numeric / boolean values), metric sanity (including
ROC-AUC > 0.85 on the synthetic signal and confusion-matrix totals),
coefficient directions, risk-band boundaries, recommendations, batch
prediction, and a save/load round-trip of the trained model.

## Project layout

```text
main.py                          CLI: demo / train / predict / predict-csv
student_risk/
  __init__.py                    public API exports
  data.py                        deterministic synthetic data + feature ranges
  model.py                       validation, pipeline, metrics, explanations
tests/test_student_risk.py       15 unit tests
examples/
  sample_students.csv            sample input for predict-csv (4 students)
  api_usage.py                   runnable programmatic API example
requirements.txt                 scikit-learn>=1.3 (only dependency)
NOTICE.txt                       upstream attribution
LICENSE                          MIT (original code in this repo)
```

## Limitations & ethics

- **Synthetic data only.** The generator encodes assumptions, not evidence.
  Feature weights, distributions, and the 25% at-risk rate are invented for
  demonstration; real relationships could differ in size or even direction.
- **Not a decision tool.** A risk score must never be used to label,
  penalize, or deny opportunities to a student. The intended use of this
  kind of model is to *offer* support earlier, with a human making the
  final call.
- **No fairness analysis.** Demographics are deliberately absent from the
  features, but proxies (e.g. commute time) can still correlate with
  socioeconomic status. Any real deployment would need bias audits across
  groups before use.
- **Probability ≠ certainty.** Scores are rounded, uncalibrated beyond the
  logistic model itself, and extreme values (0.0003, 1.0000) reflect how
  separable the synthetic data is — not real-world confidence.
- **Single split evaluation.** Metrics come from one stratified hold-out
  split, not cross-validation; small changes in seed or `n` will move them.

## What I learned

- Put preprocessing *inside* the pipeline — it removes a whole class of
  train/serve skew and leakage bugs.
- Report the confusion matrix and recall, not just accuracy: with 25%
  positives, accuracy alone hides the errors that matter.
- An explainable model (coefficients + per-student factor contributions) is
  easier to trust and debug than a black box for this kind of triage.
- Synthetic data is great for a runnable demo, but the honest label
  "synthetic" has to travel with every metric you quote.
- Keeping rule-based advice visibly separate from model output prevents
  users from over-trusting either signal.

## Roadmap

- [ ] Cross-validation and probability calibration (e.g. `CalibratedClassifierCV`)
- [ ] Threshold analysis: precision/recall trade-off curve for the risk bands
- [ ] Optional real-data adapter with a documented, consented dataset schema
- [ ] Fairness report template (per-group recall / false-positive rates)
- [ ] Replace pickle persistence with a safer serialization format

## Attribution & license

Original application code by Ammar. This project uses
[scikit-learn](https://github.com/scikit-learn/scikit-learn), licensed under
**BSD-3-Clause**; no upstream scikit-learn code is copied here. See
[`NOTICE.txt`](NOTICE.txt). The original code in this repository may be
reused under the MIT License (see [`LICENSE`](LICENSE)).


---

## 🖼️ Project Snapshot

![Student Risk Predictor cover](https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Student%20Risk%20Predictor&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Student Risk Predictor repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=student-risk-predictor&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
