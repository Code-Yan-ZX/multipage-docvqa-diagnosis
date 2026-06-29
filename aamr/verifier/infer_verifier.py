import os

import joblib
import numpy as np

from aamr.abstention.calibrate import apply_temperature
from aamr.verifier.feature_builder import INV_LABEL_MAP


class VerifierInferencer:
    def __init__(self, verifier_dir: str, use_calibration: bool = True) -> None:
        self.verifier_dir = verifier_dir
        self.model = joblib.load(os.path.join(verifier_dir, "model.joblib"))
        self.scaler = joblib.load(os.path.join(verifier_dir, "scaler.joblib"))
        self.calibration = {"temperature": 1.0}
        self.use_calibration = use_calibration

        cal_path = os.path.join(verifier_dir, "calibration.json")
        if os.path.exists(cal_path):
            import json

            with open(cal_path, "r", encoding="utf-8") as f:
                self.calibration = json.load(f)

    def infer(self, features: list[float]) -> dict:
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        probs = self.model.predict_proba(x_scaled)
        classes = [int(c) for c in self.model.classes_.tolist()]

        raw_probs = probs.copy()
        if self.use_calibration:
            t = float(self.calibration.get("temperature", 1.0))
            probs = apply_temperature(probs, t)

        probs = probs[0]
        raw_probs = raw_probs[0]

        order = np.argsort(-probs)
        pred_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else pred_idx
        pred_class_id = classes[pred_idx]
        second_class_id = classes[second_idx]

        labels = {
            "sufficient": 0.0,
            "insufficient": 0.0,
            "contradictory": 0.0,
        }
        raw_labels = {
            "sufficient": 0.0,
            "insufficient": 0.0,
            "contradictory": 0.0,
        }
        for i, class_id in enumerate(classes):
            label_name = INV_LABEL_MAP.get(class_id, str(class_id))
            labels[label_name] = float(probs[i])
            raw_labels[label_name] = float(raw_probs[i])

        calibrated_score = float(probs[pred_idx])
        margin = float(probs[pred_idx] - probs[second_idx])

        return {
            "pred_label": INV_LABEL_MAP.get(pred_class_id, str(pred_class_id)),
            "verifier_probs": labels,
            "raw_probs": raw_labels,
            "calibrated_score": calibrated_score,
            "margin": margin,
            "second_label": INV_LABEL_MAP.get(second_class_id, str(second_class_id)),
        }
