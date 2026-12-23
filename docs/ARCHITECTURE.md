# Architecture — Student Risk Predictor

This document explains how the project is put together and why. It
complements the [README](../README.md), which covers usage, results, and
the honest scope of the synthetic data. Nothing here changes that scope:
the training data is synthetic (fixed seed), every metric describes that
synthetic data only, and the model must not be used to make decisions
about real students without real, consented data, proper validation, and
human oversight.

## System context

```mermaid
flowchart LR
    accTitle: Student Risk Predictor system context
    accDescr: A user runs the CLI or Python API; the package generates synthetic data, trains a scikit-learn pipeline, and returns a probability, risk band, top factors, and separate rule-based suggestions.
    U["User<br/>(CLI or Python API)"] --> P["student_risk package"]
    P --> D["Synthetic data generator<br/>student_risk/data.py<br/>seed 42, n=1200"]
    P --> M["scikit-learn Pipeline<br/>StandardScaler → LogisticRegression<br/>class_weight=balanced"]
    M --> O["Prediction<br/>probability + risk band<br/>+ top factors"]
    P --> R["Rule-based support suggestions<br/>(separate from the model)"]
    O --> U
    R --> U
```

## Components and boundaries

| Component | Responsibility | Boundary rule |
|---|---|---|
| Synthetic data generator (`student_risk/data.py`) | Generates 1,200 synthetic students from seven study-related features with a documented latent score plus Gaussian noise, fixed seed 42 | The latent weights are **not** handed to the model; it must recover the signal from the features |
| Training pipeline | Stratified split (900 train / 300 held-out test), then `StandardScaler → LogisticRegression(class_weight="balanced")` inside one scikit-learn `Pipeline` | Preprocessing lives **inside** the pipeline, so the scaler is fitted on training data only and can never leak into prediction |
| Prediction (`predict_one()`) | Returns a probability, a risk band, and the top contributing factors for one student | Explanations are exact for this linear model: largest standardized contributions (`coef × standardized value`), not a black-box approximation |
| Rule-based suggestions | Transparent support tips (for example, attendance below 75% → agree a catch-up plan) | Kept **separate from the model**; never disguised as model output, and either signal alone should not drive a decision about a person |
| Input validation | Rejects missing, non-numeric, boolean, non-finite, or out-of-range values with a clear error | No silent imputation or clipping; invalid CLI input exits with code 2 and an `error: …` message on stderr |
| CLI (`main.py`) | `demo`, `train`, `predict`, and `predict-csv` commands; optional metrics JSON and model pickle export | A saved model is a Python pickle: only load model files you trust |

## Prediction flow

```mermaid
sequenceDiagram
    accTitle: Single-student prediction flow
    accDescr: Input is validated, standardized by the fitted scaler, scored by logistic regression, banded by probability, explained by coefficient contributions, and paired with independent rule-based suggestions.
    participant U as User
    participant V as Validation
    participant S as StandardScaler (fitted on train only)
    participant L as LogisticRegression
    participant E as Explanation
    participant R as Rule-based suggestions
    U->>V: seven feature values
    V-->>U: clear error if missing / non-numeric / out of range
    V->>S: validated features
    S->>L: standardized features
    L-->>E: probability + standardized coefficients
    E-->>U: probability, risk band, top factors
    V->>R: validated features
    R-->>U: transparent support suggestions (independent signal)
```

Risk bands: `low` < 0.35 ≤ `medium` < 0.65 ≤ `high`. The `at_risk`
boolean uses the standard 0.5 probability threshold. Probabilities are
rounded to 4 decimals, so `1.0000` means "≥ 0.99995", not certainty.

## Design decisions

| Decision | Alternative considered | Why this choice |
|---|---|---|
| Logistic regression | Black-box model | Explainability beats raw power here: standardized coefficients are directly readable and every prediction decomposes into per-feature contributions |
| Recall over precision (`class_weight="balanced"`) | Optimizing accuracy or precision | For offering support, missing a struggling student (false negative) is worse than offering help to a student who turns out fine (false positive) |
| Rules separate from the model | Folding tips into the score | An advisor can see which signal said what; the README documents a case where the model says `high` while no rule fires |
| Strict validation, no imputation | Silent clipping / mean imputation | A wrong-but-confident score has a human cost; a clear error is safer |
| Synthetic data with a fixed seed | Real student records | Anyone can run and test the project without real records; the trade-off is stated up front and metrics are scoped to the synthetic data |

## Invariants

1. The scaler is fitted on training data only (pipeline-internal preprocessing).
2. The data generator's latent weights are never exposed to the model.
3. Rule-based suggestions are never presented as model output.
4. Invalid input is rejected, never silently repaired.
5. Every reported metric is scoped to the synthetic data (seed 42, 900/300 split).

## Stack

| Layer | Technology | Official reference |
|---|---|---|
| Language | Python 3.x | https://www.python.org/ |
| Machine learning | scikit-learn ≥ 1.3 (the only dependency) | https://scikit-learn.org/ |

## Extending the project

- **Real data path:** replace the synthetic generator with a consented,
  validated dataset behind the same seven-feature contract, then re-run
  the held-out evaluation before trusting any metric.
- **New features:** add the feature to the generator, the validation
  ranges, and the feature table in the README together, so the contract
  stays in one place.
- **Model comparison:** any alternative model must keep the explanation
  contract (per-feature contributions) or document why it cannot.
