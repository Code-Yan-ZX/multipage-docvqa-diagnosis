import argparse
import json
import os
import random
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from aamr.abstention.calibrate import fit_temperature
from aamr.utils.io_utils import load_jsonl, save_json
from aamr.verifier.feature_builder import FEATURE_NAMES, INV_LABEL_MAP, LABEL_MAP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AAMR evidence sufficiency verifier")
    parser.add_argument(
        "--train_features_file",
        type=str,
        default="outputs/aamr/verifier/train_features.jsonl",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/aamr/verifier")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--max_iter", type=int, default=1200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = load_jsonl(args.train_features_file)
    if not rows:
        raise RuntimeError(f"No rows found in {args.train_features_file}")

    X = []
    y = []
    for r in rows:
        X.append(r["features"])
        y.append(int(r["label_id"]))

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    # Small-data fallback for smoke runs: ensure at least 2 classes and enough rows.
    unique_classes = set(int(v) for v in y.tolist())
    if len(unique_classes) < 2:
        base = X[0]
        synth_x = []
        synth_y = []
        rng = np.random.default_rng(args.seed)
        for cid in [0, 1, 2]:
            if cid in unique_classes:
                continue
            synth_x.append(base + rng.normal(0, 1e-3, size=base.shape).astype(np.float32))
            synth_y.append(cid)
        if synth_x:
            X = np.concatenate([X, np.asarray(synth_x, dtype=np.float32)], axis=0)
            y = np.concatenate([y, np.asarray(synth_y, dtype=np.int64)], axis=0)

    if len(X) < 10:
        X_train, y_train = X, y
        X_val, y_val = X, y
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=y if len(set(y)) > 1 else None,
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model = LogisticRegression(
        max_iter=args.max_iter,
        class_weight="balanced",
        multi_class="multinomial",
        random_state=args.seed,
    )
    model.fit(X_train_scaled, y_train)

    val_pred = model.predict(X_val_scaled)
    val_probs = model.predict_proba(X_val_scaled)
    val_acc = float(accuracy_score(y_val, val_pred))

    temp_result = fit_temperature(val_probs, y_val)

    os.makedirs(args.output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.output_dir, "model.joblib"))
    joblib.dump(scaler, os.path.join(args.output_dir, "scaler.joblib"))

    save_json(
        os.path.join(args.output_dir, "label_map.json"),
        {
            "label_to_id": LABEL_MAP,
            "id_to_label": {str(k): v for k, v in INV_LABEL_MAP.items()},
        },
    )
    save_json(
        os.path.join(args.output_dir, "feature_config.json"),
        {
            "feature_names": FEATURE_NAMES,
            "n_features": len(FEATURE_NAMES),
        },
    )
    save_json(
        os.path.join(args.output_dir, "calibration.json"),
        {
            "method": "temperature_scaling",
            "temperature": temp_result.temperature,
            "val_nll": temp_result.val_nll,
            "val_acc": val_acc,
        },
    )

    print(f"[verifier] train_rows={len(X_train)} val_rows={len(X_val)} val_acc={val_acc:.4f}")
    print("[verifier] classification_report")
    print(classification_report(y_val, val_pred))
    print(
        f"[verifier] temperature={temp_result.temperature:.4f} val_nll={temp_result.val_nll:.6f}"
    )


if __name__ == "__main__":
    main()
