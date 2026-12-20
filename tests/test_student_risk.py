"""Unit tests — run with:  python -m unittest discover -s tests -v"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from student_risk import FEATURES, RiskModel, train_model, validate_student  # noqa: E402
from student_risk.data import generate_students  # noqa: E402
from student_risk.model import recommendations, risk_band  # noqa: E402

GOOD = {
    "attendance_rate": 0.95, "study_hours_week": 16, "assignment_completion": 0.98,
    "previous_gpa": 3.6, "sleep_hours": 7.5, "commute_minutes": 25, "missed_deadlines": 0,
}
STRUGGLING = {
    "attendance_rate": 0.5, "study_hours_week": 2, "assignment_completion": 0.35,
    "previous_gpa": 1.6, "sleep_hours": 5.0, "commute_minutes": 100, "missed_deadlines": 7,
}


class DataTests(unittest.TestCase):
    def test_generate_is_deterministic(self):
        self.assertEqual(generate_students(50, seed=7), generate_students(50, seed=7))

    def test_generate_shapes_and_labels(self):
        rows, labels = generate_students(200, seed=1)
        self.assertEqual(len(rows), 200)
        self.assertEqual(len(labels), 200)
        self.assertTrue(set(labels) <= {0, 1})
        self.assertTrue(all(set(r) == set(FEATURES) for r in rows))

    def test_generate_rejects_non_positive_n(self):
        with self.assertRaises(ValueError):
            generate_students(0)


class ValidationTests(unittest.TestCase):
    def test_validate_returns_feature_order(self):
        values = validate_student(GOOD)
        self.assertEqual(values, [GOOD[f] for f in FEATURES])

    def test_missing_feature_rejected(self):
        with self.assertRaises(ValueError):
            validate_student({"attendance_rate": 0.9})

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            validate_student({**GOOD, "attendance_rate": 1.5})
        with self.assertRaises(ValueError):
            validate_student({**GOOD, "previous_gpa": -0.1})

    def test_non_numeric_and_bool_rejected(self):
        with self.assertRaises(TypeError):
            validate_student({**GOOD, "sleep_hours": "seven"})
        with self.assertRaises(TypeError):
            validate_student({**GOOD, "missed_deadlines": True})


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_model(n=800, seed=42)

    def test_metrics_are_sane(self):
        m = self.model.metrics
        self.assertEqual(m["n_train"] + m["n_test"], 800)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            self.assertGreaterEqual(m[key], 0.0)
            self.assertLessEqual(m[key], 1.0)
        # Synthetic signal is strong; a working pipeline must beat chance clearly.
        self.assertGreater(m["roc_auc"], 0.85)
        cm = m["confusion_matrix"]
        self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], m["n_test"])

    def test_struggling_scores_higher_than_engaged(self):
        good = self.model.predict_one(GOOD)
        bad = self.model.predict_one(STRUGGLING)
        self.assertGreater(bad["probability"], good["probability"])
        self.assertEqual(good["risk_band"], "low")
        self.assertEqual(bad["risk_band"], "high")
        self.assertTrue(bad["at_risk"])
        self.assertFalse(good["at_risk"])

    def test_prediction_shape(self):
        result = self.model.predict_one(GOOD)
        self.assertEqual(
            set(result),
            {"at_risk", "probability", "risk_band", "recommendations", "top_factors"},
        )
        self.assertEqual(len(result["top_factors"]), 3)

    def test_predict_many(self):
        results = self.model.predict_many([GOOD, STRUGGLING])
        self.assertEqual(len(results), 2)

    def test_coefficient_directions(self):
        coef = self.model.coefficients()
        self.assertLess(coef["attendance_rate"], 0)
        self.assertLess(coef["assignment_completion"], 0)
        self.assertGreater(coef["missed_deadlines"], 0)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pkl"
            self.model.save(path)
            loaded = RiskModel.load(path)
            self.assertEqual(
                loaded.predict_one(GOOD)["probability"],
                self.model.predict_one(GOOD)["probability"],
            )


class HelperTests(unittest.TestCase):
    def test_risk_band_boundaries(self):
        self.assertEqual(risk_band(0.0), "low")
        self.assertEqual(risk_band(0.349), "low")
        self.assertEqual(risk_band(0.35), "medium")
        self.assertEqual(risk_band(0.65), "high")
        self.assertEqual(risk_band(1.0), "high")
        with self.assertRaises(ValueError):
            risk_band(1.1)

    def test_recommendations_flag_struggling_student(self):
        tips = recommendations(STRUGGLING)
        self.assertGreaterEqual(len(tips), 4)
        self.assertEqual(len(recommendations(GOOD)), 1)  # the "no flags" message


if __name__ == "__main__":
    unittest.main()
