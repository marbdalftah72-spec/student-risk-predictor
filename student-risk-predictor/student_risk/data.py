"""Deterministic synthetic data generation.

The dataset is synthetic by design: it lets anyone run and test the
project end-to-end without real student records. Metrics reported by
this project therefore describe performance on synthetic data only and
must not be presented as real-world academic performance.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

FEATURES = [
    "attendance_rate",        # 0.0 - 1.0
    "study_hours_week",       # 0 - 40
    "assignment_completion",  # 0.0 - 1.0
    "previous_gpa",           # 0.0 - 4.0
    "sleep_hours",            # 3 - 12
    "commute_minutes",        # 0 - 180
    "missed_deadlines",       # 0 - 20 (integer)
]

RANGES: Dict[str, Tuple[float, float]] = {
    "attendance_rate": (0.0, 1.0),
    "study_hours_week": (0.0, 40.0),
    "assignment_completion": (0.0, 1.0),
    "previous_gpa": (0.0, 4.0),
    "sleep_hours": (3.0, 12.0),
    "commute_minutes": (0.0, 180.0),
    "missed_deadlines": (0.0, 20.0),
}


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_students(n: int = 1200, seed: int = 42) -> Tuple[List[Dict[str, float]], List[int]]:
    """Return (rows, labels). Label 1 = at risk, 0 = not at risk.

    A latent risk score combines the features with fixed, documented
    weights plus Gaussian noise; the label is 1 when the score crosses
    zero. The weights encode common-sense directions only (more
    attendance/study/completion/GPA/sleep lowers risk; longer commute
    and more missed deadlines raise it).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    rows: List[Dict[str, float]] = []
    labels: List[int] = []
    for _ in range(n):
        row = {
            "attendance_rate": round(_clip(rng.gauss(0.82, 0.14), 0.05, 1.0), 3),
            "study_hours_week": round(_clip(rng.gauss(11, 5), 0, 35), 1),
            "assignment_completion": round(_clip(rng.gauss(0.84, 0.16), 0.05, 1.0), 3),
            "previous_gpa": round(_clip(rng.gauss(2.9, 0.55), 0.5, 4.0), 2),
            "sleep_hours": round(_clip(rng.gauss(7.0, 1.1), 3.5, 11), 1),
            "commute_minutes": round(_clip(rng.gauss(42, 28), 0, 170), 0),
            "missed_deadlines": float(max(0, min(15, round(rng.gauss(1.6, 1.9))))),
        }
        score = (
            -3.2 * row["attendance_rate"]
            -0.11 * row["study_hours_week"]
            -2.6 * row["assignment_completion"]
            -0.85 * row["previous_gpa"]
            -0.28 * row["sleep_hours"]
            +0.012 * row["commute_minutes"]
            +0.42 * row["missed_deadlines"]
            + 8.1
            + rng.gauss(0, 0.85)
        )
        rows.append(row)
        labels.append(1 if score > 0 else 0)
    return rows, labels
