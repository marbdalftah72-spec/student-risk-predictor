"""Student Risk Predictor — CLI.

Original application code by Ammar, using scikit-learn (BSD-3-Clause).
Attribution: https://github.com/scikit-learn/scikit-learn

Examples:
    python main.py                      # demo: train + 3 example students
    python main.py train --metrics-out metrics.json --model-out model.pkl
    python main.py predict --attendance-rate 0.55 --study-hours-week 3 \
        --assignment-completion 0.4 --previous-gpa 1.8 --sleep-hours 5.5 \
        --commute-minutes 80 --missed-deadlines 5
    python main.py predict-csv examples/sample_students.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from student_risk import FEATURES, train_model

EXAMPLE_STUDENTS = [
    {
        "name": "Example A (engaged)",
        "attendance_rate": 0.95, "study_hours_week": 16, "assignment_completion": 0.98,
        "previous_gpa": 3.6, "sleep_hours": 7.5, "commute_minutes": 25, "missed_deadlines": 0,
    },
    {
        "name": "Example B (borderline)",
        "attendance_rate": 0.78, "study_hours_week": 8, "assignment_completion": 0.72,
        "previous_gpa": 2.6, "sleep_hours": 6.5, "commute_minutes": 55, "missed_deadlines": 2,
    },
    {
        "name": "Example C (struggling)",
        "attendance_rate": 0.52, "study_hours_week": 3, "assignment_completion": 0.38,
        "previous_gpa": 1.7, "sleep_hours": 5.2, "commute_minutes": 95, "missed_deadlines": 6,
    },
]


def _print_prediction(label: str, result: dict) -> None:
    print(f"\n{label}")
    print(f"  at_risk={result['at_risk']}  probability={result['probability']:.4f}  "
          f"band={result['risk_band']}")
    print("  top factors: " + ", ".join(
        f"{f['feature']} ({f['direction']}, {f['contribution']:+.3f})"
        for f in result["top_factors"]
    ))
    for tip in result["recommendations"]:
        print(f"  - {tip}")


def cmd_demo(_args: argparse.Namespace) -> int:
    model = train_model()
    print("Student Risk Predictor (synthetic data demo)")
    print(json.dumps(model.metrics, indent=2))
    print("\nStandardized coefficients (positive = raises risk):")
    for name, coef in model.coefficients().items():
        print(f"  {name:24s} {coef:+.4f}")
    for student in EXAMPLE_STUDENTS:
        features = {k: v for k, v in student.items() if k != "name"}
        _print_prediction(student["name"], model.predict_one(features))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    model = train_model(n=args.n, seed=args.seed)
    print(json.dumps(model.metrics, indent=2))
    if args.metrics_out:
        Path(args.metrics_out).write_text(json.dumps(model.metrics, indent=2) + "\n", encoding="utf-8")
        print(f"metrics written to {args.metrics_out}")
    if args.model_out:
        model.save(args.model_out)
        print(f"model written to {args.model_out}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    student = {name: getattr(args, name) for name in FEATURES}
    result = train_model().predict_one(student)
    print(json.dumps(result, indent=2))
    return 0


def cmd_predict_csv(args: argparse.Namespace) -> int:
    model = train_model()
    with open(args.csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [f for f in FEATURES if f not in (reader.fieldnames or [])]
        if missing:
            print(f"CSV is missing columns: {', '.join(missing)}", file=sys.stderr)
            return 2
        for i, row in enumerate(reader, start=1):
            student = {name: float(row[name]) for name in FEATURES}
            _print_prediction(row.get("name") or f"row {i}", model.predict_one(student))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Student Risk Predictor (scikit-learn)")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="train on synthetic data and score 3 examples")
    p_train = sub.add_parser("train", help="train and report held-out metrics")
    p_train.add_argument("--n", type=int, default=1200)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--metrics-out", default=None)
    p_train.add_argument("--model-out", default=None)
    p_pred = sub.add_parser("predict", help="score one student")
    for name in FEATURES:
        p_pred.add_argument(f"--{name.replace('_', '-')}", dest=name, type=float, required=True)
    p_csv = sub.add_parser("predict-csv", help="score every row of a CSV file")
    p_csv.add_argument("csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {None: cmd_demo, "demo": cmd_demo, "train": cmd_train,
                "predict": cmd_predict, "predict-csv": cmd_predict_csv}
    try:
        return handlers[args.command](args)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
