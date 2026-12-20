"""Training, prediction, explanation and recommendations.

Original application code by Ammar, using scikit-learn (BSD-3-Clause).
Attribution: https://github.com/scikit-learn/scikit-learn
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, RANGES, generate_students

__all__ = ["FEATURES", "RiskModel", "train_model", "validate_student", "risk_band"]


def validate_student(student: Dict[str, float]) -> List[float]:
    """Validate one student dict and return feature values in FEATURES order."""
    if not isinstance(student, dict):
        raise TypeError("student must be a dict of feature values")
    missing = [f for f in FEATURES if f not in student]
    if missing:
        raise ValueError(f"missing features: {', '.join(missing)}")
    values: List[float] = []
    for name in FEATURES:
        raw = student[name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"{name} must be a number, got {type(raw).__name__}")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        low, high = RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"{name}={value} outside allowed range [{low}, {high}]")
        values.append(value)
    return values


def risk_band(probability: float) -> str:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if probability < 0.35:
        return "low"
    if probability < 0.65:
        return "medium"
    return "high"


def recommendations(student: Dict[str, float]) -> List[str]:
    """Transparent rule-based suggestions (not model output)."""
    tips: List[str] = []
    if student["attendance_rate"] < 0.75:
        tips.append("Attendance is below 75% — agree a catch-up / attendance plan.")
    if student["assignment_completion"] < 0.7:
        tips.append("Assignment completion is low — break work into weekly checkpoints.")
    if student["study_hours_week"] < 6:
        tips.append("Study time is under 6 h/week — build a realistic study schedule.")
    if student["missed_deadlines"] >= 3:
        tips.append("Several missed deadlines — use reminders and earlier internal deadlines.")
    if student["sleep_hours"] < 6:
        tips.append("Sleep is under 6 h — flag wellbeing support.")
    if student["commute_minutes"] >= 90:
        tips.append("Long commute (90+ min) — consider recorded lectures / timetable options.")
    if student["previous_gpa"] < 2.0:
        tips.append("Previous GPA is below 2.0 — offer tutoring / academic advising.")
    return tips or ["No rule-based flags; keep monitoring each term."]


@dataclass
class RiskModel:
    pipeline: Pipeline
    metrics: Dict[str, object] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=lambda: list(FEATURES))

    def predict_one(self, student: Dict[str, float]) -> Dict[str, object]:
        values = validate_student(student)
        probability = float(self.pipeline.predict_proba([values])[0][1])
        return {
            "at_risk": probability >= 0.5,
            "probability": round(probability, 4),
            "risk_band": risk_band(probability),
            "recommendations": recommendations(student),
            "top_factors": self.top_factors(student),
        }

    def predict_many(self, students: Sequence[Dict[str, float]]) -> List[Dict[str, object]]:
        return [self.predict_one(s) for s in students]

    def top_factors(self, student: Dict[str, float], k: int = 3) -> List[Dict[str, object]]:
        """Largest standardized coefficient contributions for this student."""
        values = validate_student(student)
        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        contributions = []
        for i, name in enumerate(self.feature_names):
            standardized = (values[i] - scaler.mean_[i]) / scaler.scale_[i]
            contribution = float(clf.coef_[0][i] * standardized)
            contributions.append(
                {
                    "feature": name,
                    "value": values[i],
                    "contribution": round(contribution, 4),
                    "direction": "raises risk" if contribution > 0 else "lowers risk",
                }
            )
        contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
        return contributions[:k]

    def coefficients(self) -> Dict[str, float]:
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        return {
            name: round(float(coef), 4)
            for name, coef in zip(self.feature_names, clf.coef_[0])
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"pipeline": self.pipeline, "metrics": self.metrics}, fh)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RiskModel":
        with Path(path).open("rb") as fh:
            payload = pickle.load(fh)  # only load model files you trust
        return cls(pipeline=payload["pipeline"], metrics=payload.get("metrics", {}))


def train_model(n: int = 1200, seed: int = 42, test_size: float = 0.25) -> RiskModel:
    """Train on synthetic data and return the model with held-out metrics."""
    rows, labels = generate_students(n=n, seed=seed)
    X = [validate_student(r) for r in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    metrics: Dict[str, object] = {
        "dataset": "synthetic (generated in student_risk/data.py)",
        "n_total": n,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "positive_rate_test": round(sum(y_test) / len(y_test), 4),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return RiskModel(pipeline=pipeline, metrics=metrics)
