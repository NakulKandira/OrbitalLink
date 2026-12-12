"""Run ORBITALINK inference for a telemetry CSV or the bundled demo row."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from config import MODEL_DIR, MODEL_FEATURES, ANOMALY_FEATURES, LATE_SLA_MS, DATA_PATH


def load_models():
    needed = [MODEL_DIR / "latency_regressor.joblib", MODEL_DIR / "late_risk_classifier.joblib",
              MODEL_DIR / "communication_fault_classifier.joblib", MODEL_DIR / "communication_anomaly_detector.joblib",
              MODEL_DIR / "model_metadata.json"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError("Trained model files are missing. Run `python main.py train` first. Missing: " + ", ".join(missing))
    return (
        joblib.load(needed[0]), joblib.load(needed[1]), joblib.load(needed[2]), joblib.load(needed[3]),
        json.loads(needed[4].read_text(encoding="utf-8")),
    )


def predict_frame(frame: pd.DataFrame) -> pd.DataFrame:
    regressor, classifier, fault_classifier, anomaly_detector, metadata = load_models()
    missing = [c for c in MODEL_FEATURES + ANOMALY_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError("Input file is missing required feature columns: " + ", ".join(sorted(set(missing))))
    output = frame.copy()
    predicted_latency = np.maximum(0, np.expm1(regressor.predict(output[MODEL_FEATURES])))
    late_probability = classifier.predict_proba(output[MODEL_FEATURES])[:, 1]
    late_flag = late_probability >= float(metadata["late_threshold"])
    fault_probability = fault_classifier.predict_proba(output[MODEL_FEATURES])[:, 1]
    fault_flag = fault_probability >= float(metadata["fault_threshold"])
    anomaly_score = anomaly_detector.decision_function(output[ANOMALY_FEATURES])
    anomaly_flag = anomaly_score < float(metadata["anomaly_threshold"])
    output["predicted_latency_ms"] = predicted_latency
    output["late_risk_probability"] = late_probability
    output["predicted_late"] = late_flag.astype(int)
    output["communication_fault_probability"] = fault_probability
    output["predicted_communication_fault"] = fault_flag.astype(int)
    output["communication_anomaly_score"] = anomaly_score
    output["predicted_communication_anomaly"] = anomaly_flag.astype(int)
    output["system_recommendation"] = np.select(
        [fault_flag, late_flag, anomaly_flag],
        ["COMMUNICATION DISTURBANCE RISK — INVESTIGATE LINK", "LATE DELIVERY RISK — MONITOR BUFFER / CONTACT", "NOVEL LINK BEHAVIOUR — REVIEW TELEMETRY"],
        default="COMMUNICATION LINK NOMINAL",
    )
    return output


def main():
    parser = argparse.ArgumentParser(description="Predict rocket/spacecraft telemetry delivery risk")
    parser.add_argument("--input", type=Path, help="CSV containing the input feature columns")
    parser.add_argument("--output", type=Path, default=Path("prediction_output.csv"))
    parser.add_argument("--demo-row", action="store_true", help="Use the first row from the generated dataset")
    args = parser.parse_args()
    if args.demo_row:
        if not DATA_PATH.exists():
            raise FileNotFoundError("Dataset not found. Run `python main.py generate` first.")
        frame = pd.read_csv(DATA_PATH, nrows=1)
    elif args.input:
        frame = pd.read_csv(args.input)
    else:
        parser.error("Provide --input <file.csv> or --demo-row")
    result = predict_frame(frame)
    result.to_csv(args.output, index=False)
    cols = ["predicted_latency_ms", "late_risk_probability", "predicted_late",
            "communication_fault_probability", "predicted_communication_fault",
            "predicted_communication_anomaly", "system_recommendation"]
    print(result[cols].to_string(index=False))
    print(f"\nPrediction saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
