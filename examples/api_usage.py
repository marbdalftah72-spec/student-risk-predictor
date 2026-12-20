"""Programmatic API example for Student Risk Predictor.

Run from the repository root:

    python examples/api_usage.py

Trains the model on the built-in synthetic dataset (seed 42), scores two
example students, prints the standardized coefficients, and demonstrates
that invalid input is rejected with a clear error.

Reminder: the data is synthetic. Scores here illustrate the API only and
say nothing about any real student.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from student_risk import train_model  # noqa: E402

STUDENTS = {
    "engaged": {
        "attendance_rate": 0.95,
        "study_hours_week": 16,
        "assignment_completion": 0.98,
        "previous_gpa": 3.6,
        "sleep_hours": 7.5,
        "commute_minutes": 25,
        "missed_deadlines": 0,
    },
    "needs support": {
        "attendance_rate": 0.55,
        "study_hours_week": 3,
        "assignment_completion": 0.4,
        "previous_gpa": 1.8,
        "sleep_hours": 5.5,
        "commute_minutes": 80,
        "missed_deadlines": 5,
    },
}


def main() -> int:
    model = train_model()  # n=1200 synthetic students, seed=42
    print("Held-out metrics (synthetic data):")
    print(json.dumps(model.metrics, indent=2))

    print("\nStandardized coefficients (positive = raises risk):")
    for name, coef in model.coefficients().items():
        print(f"  {name:24s} {coef:+.4f}")

    for label, student in STUDENTS.items():
        result = model.predict_one(student)
        print(f"\n{label}: probability={result['probability']:.4f} "
              f"band={result['risk_band']} at_risk={result['at_risk']}")
        for factor in result["top_factors"]:
            print(f"  {factor['feature']:24s} {factor['direction']:12s} "
                  f"contribution={factor['contribution']:+.4f}")
        for tip in result["recommendations"]:
            print(f"  - {tip}")

    # Validation is strict: out-of-range input raises instead of guessing.
    try:
        model.predict_one({**STUDENTS["engaged"], "attendance_rate": 1.5})
    except ValueError as exc:
        print(f"\nInvalid input correctly rejected: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
