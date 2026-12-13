"""Probability calibration. Lives in its own module so saved models unpickle the same way whether they were
trained via `python -m retention.model` (module = __main__) or from Dagster."""
import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Logistic recalibration on the logit of the raw score. Strictly monotone, so ranking metrics are unchanged
    (isotonic regression's step function creates ties and lowered test PR-AUC from 0.31 to 0.27)."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr = LogisticRegression(C=1e6).fit(self._logit(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._logit(p))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)
