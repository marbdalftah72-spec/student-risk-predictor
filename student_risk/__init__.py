"""Student Risk Predictor — original application code by Ammar.

Built using scikit-learn (BSD-3-Clause). See NOTICE.txt for attribution.
No upstream scikit-learn code is copied in this project.
"""

from .model import FEATURES, RiskModel, train_model, validate_student

__all__ = ["FEATURES", "RiskModel", "train_model", "validate_student"]
__version__ = "1.0.0"
