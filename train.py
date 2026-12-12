"""Train, compare, and evaluate ORBITALINK's ML models.

The split is by complete mission IDs in chronological order, preventing rows
from the same mission appearing in both training and test sets.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, fbeta_score,
)
from sklearn.pipeline import Pipeline

from config import DATA_PATH, MODEL_DIR, REPORT_DIR, METRICS_PATH, MODEL_FEATURES, ANOMALY_FEATURES, LATE_SLA_MS
from features import make_tree_preprocessor

warnings.filterwarnings("ignore", category=UserWarning)


def split_by_mission(df: pd.DataFrame):
    missions = sorted(df["mission_id"].astype(str).unique())
    if len(missions) < 5:
        raise ValueError("At least 5 distinct mission IDs are required for train/validation/test splitting.")
    n = len(missions)
    n_train = max(3, int(n * 0.65))
    n_val = max(1, int(n * 0.17))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    train_ids = missions[:n_train]
    val_ids = missions[n_train:n_train + n_val]
    test_ids = missions[n_train + n_val:]
    return (
        df[df.mission_id.astype(str).isin(train_ids)].copy(),
        df[df.mission_id.astype(str).isin(val_ids)].copy(),
        df[df.mission_id.astype(str).isin(test_ids)].copy(),
        {"train_missions": train_ids, "validation_missions": val_ids, "test_missions": test_ids},
    )


def _save_regression_plot(y_true, y_pred, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, s=9, alpha=0.35)
    limit = max(float(np.percentile(y_true, 99)), float(np.percentile(y_pred, 99)), 1)
    ax.plot([0, limit], [0, limit], linestyle="--", linewidth=1.5)
    ax.set(xlabel="Actual end-to-end latency (ms)", ylabel="Predicted latency (ms)",
           title="ORBITALINK — latency prediction on held-out missions")
    ax.set_xlim(0, limit * 1.03)
    ax.set_ylim(0, limit * 1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_confusion_plot(y_true, y_pred, path, title="Late-delivery risk — confusion matrix", class_names=("On time", "Late")):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(cm)
    ax.set_xticks([0, 1], labels=list(class_names))
    ax.set_yticks([0, 1], labels=list(class_names))
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_importance(model, path, top_n=18):
    pre = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    names = pre.get_feature_names_out()
    values = estimator.feature_importances_
    order = np.argsort(values)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.asarray(names)[order], values[order])
    ax.set_xlabel("Impurity-based feature importance")
    ax.set_title("Features contributing to late-delivery classification")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(data_path: Path = DATA_PATH):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    train_df, val_df, test_df, split_info = split_by_mission(df)

    X_train, X_val = train_df[MODEL_FEATURES], val_df[MODEL_FEATURES]
    X_test = test_df[MODEL_FEATURES]
    y_train = train_df["end_to_end_latency_ms"].to_numpy()
    y_val = val_df["end_to_end_latency_ms"].to_numpy()
    y_test = test_df["end_to_end_latency_ms"].to_numpy()

    # Regression candidates estimate the continuous end-to-end delivery delay.
    regression_candidates = {
        "extra_trees": ExtraTreesRegressor(
            n_estimators=240, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=42,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=220, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=42,
        ),
    }
    reg_validation = {}
    reg_models = {}
    for name, estimator in regression_candidates.items():
        pipe = Pipeline([("preprocessor", make_tree_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, np.log1p(y_train))
        pred = np.maximum(0, np.expm1(pipe.predict(X_val)))
        rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
        reg_validation[name] = {"MAE_ms": float(mean_absolute_error(y_val, pred)), "RMSE_ms": rmse,
                                "R2": float(r2_score(y_val, pred))}
        reg_models[name] = pipe
    best_reg_name = min(reg_validation, key=lambda name: reg_validation[name]["RMSE_ms"])
    best_reg = reg_models[best_reg_name]
    reg_test_pred = np.maximum(0, np.expm1(best_reg.predict(X_test)))

    # Classification predicts whether the packet batch will breach the demo SLA.
    y_late_train = train_df["late_delivery"].astype(int).to_numpy()
    y_late_val = val_df["late_delivery"].astype(int).to_numpy()
    y_late_test = test_df["late_delivery"].astype(int).to_numpy()
    classifier = Pipeline([
        ("preprocessor", make_tree_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=260, min_samples_leaf=2, max_features=0.9,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42,
        )),
    ])
    classifier.fit(X_train, y_late_train)
    val_prob = classifier.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.15, 0.85, 71)
    threshold_scores = [f1_score(y_late_val, (val_prob >= th).astype(int), zero_division=0) for th in thresholds]
    best_threshold = float(thresholds[int(np.argmax(threshold_scores))])
    test_prob = classifier.predict_proba(X_test)[:, 1]
    test_late_pred = (test_prob >= best_threshold).astype(int)
    classifier_test_metrics = {
        "accuracy": float(accuracy_score(y_late_test, test_late_pred)),
        "precision": float(precision_score(y_late_test, test_late_pred, zero_division=0)),
        "recall": float(recall_score(y_late_test, test_late_pred, zero_division=0)),
        "f1": float(f1_score(y_late_test, test_late_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_late_test, test_prob)) if len(np.unique(y_late_test)) > 1 else None,
        "decision_threshold": best_threshold,
        "sla_ms": LATE_SLA_MS,
        "classification_report": classification_report(y_late_test, test_late_pred, output_dict=True, zero_division=0),
    }

    # Supervised communication-disturbance classifier. This predicts known
    # disturbance modes represented by the simulator's labelled fault events.
    y_fault_train = train_df["communication_fault"].astype(int).to_numpy()
    y_fault_val = val_df["communication_fault"].astype(int).to_numpy()
    y_fault_test = test_df["communication_fault"].astype(int).to_numpy()
    fault_classifier = Pipeline([
        ("preprocessor", make_tree_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=280, min_samples_leaf=2, max_features=0.9,
            class_weight="balanced_subsample", n_jobs=-1, random_state=142,
        )),
    ])
    fault_classifier.fit(X_train, y_fault_train)
    fault_val_prob = fault_classifier.predict_proba(X_val)[:, 1]
    fault_thresholds = np.linspace(0.10, 0.90, 81)
    # Use F2 on validation to give recall more weight: an early warning system
    # should avoid silently missing communication disturbances, while still
    # reporting precision so operators can judge alert burden.
    fault_f2_values = [fbeta_score(y_fault_val, (fault_val_prob >= th).astype(int), beta=2, zero_division=0)
                       for th in fault_thresholds]
    fault_threshold = float(fault_thresholds[int(np.argmax(fault_f2_values))])
    fault_test_prob = fault_classifier.predict_proba(X_test)[:, 1]
    fault_test_pred = (fault_test_prob >= fault_threshold).astype(int)
    fault_test_metrics = {
        "accuracy": float(accuracy_score(y_fault_test, fault_test_pred)),
        "precision": float(precision_score(y_fault_test, fault_test_pred, zero_division=0)),
        "recall": float(recall_score(y_fault_test, fault_test_pred, zero_division=0)),
        "f1": float(f1_score(y_fault_test, fault_test_pred, zero_division=0)),
        "f2": float(fbeta_score(y_fault_test, fault_test_pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_fault_test, fault_test_prob)) if len(np.unique(y_fault_test)) > 1 else None,
        "threshold_objective": "validation_F2_recall_weighted",
        "decision_threshold": fault_threshold,
        "classification_report": classification_report(y_fault_test, fault_test_pred, output_dict=True, zero_division=0),
    }

    # Unsupervised anomaly detection: fit only on nominal (non-fault) training rows.
    # Ground-truth fault labels are withheld from the Isolation Forest itself.
    anomaly_train = train_df[train_df["communication_fault"] == 0][ANOMALY_FEATURES]
    anomaly_val = val_df[ANOMALY_FEATURES]
    anomaly_test = test_df[ANOMALY_FEATURES]
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline as SkPipeline
    anomaly_model = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", IsolationForest(n_estimators=280, contamination="auto", random_state=42, n_jobs=-1)),
    ])
    anomaly_model.fit(anomaly_train)
    val_scores = anomaly_model.decision_function(anomaly_val)
    val_clean_scores = val_scores[val_df["communication_fault"].to_numpy() == 0]
    anomaly_threshold = float(np.percentile(val_clean_scores, 5)) if len(val_clean_scores) else float(np.percentile(val_scores, 5))
    test_scores = anomaly_model.decision_function(anomaly_test)
    anomaly_pred = (test_scores < anomaly_threshold).astype(int)
    fault_true = test_df["communication_fault"].astype(int).to_numpy()
    anomaly_metrics = {
        "precision": float(precision_score(fault_true, anomaly_pred, zero_division=0)),
        "recall": float(recall_score(fault_true, anomaly_pred, zero_division=0)),
        "f1": float(f1_score(fault_true, anomaly_pred, zero_division=0)),
        "false_positive_rate_on_nominal": float(anomaly_pred[fault_true == 0].mean()) if np.any(fault_true == 0) else None,
        "decision_threshold": anomaly_threshold,
    }

    joblib.dump(best_reg, MODEL_DIR / "latency_regressor.joblib", compress=3)
    joblib.dump(classifier, MODEL_DIR / "late_risk_classifier.joblib", compress=3)
    joblib.dump(fault_classifier, MODEL_DIR / "communication_fault_classifier.joblib", compress=3)
    joblib.dump(anomaly_model, MODEL_DIR / "communication_anomaly_detector.joblib", compress=3)
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"regression_model": best_reg_name, "late_threshold": best_threshold,
                   "fault_threshold": fault_threshold, "anomaly_threshold": anomaly_threshold, "sla_ms": LATE_SLA_MS,
                   "model_features": MODEL_FEATURES, "anomaly_features": ANOMALY_FEATURES}, f, indent=2)

    _save_regression_plot(y_test, reg_test_pred, REPORT_DIR / "latency_actual_vs_predicted.png")
    _save_confusion_plot(y_late_test, test_late_pred, REPORT_DIR / "late_delivery_confusion_matrix.png")
    _save_confusion_plot(
        y_fault_test, fault_test_pred, REPORT_DIR / "communication_fault_confusion_matrix.png",
        title="Communication disturbance — confusion matrix", class_names=("Nominal", "Disturbance"),
    )
    _save_importance(classifier, REPORT_DIR / "late_risk_feature_importance.png")

    # Save a compact, row-level test prediction file for inspection/demo.
    result = test_df[["mission_id", "mission_elapsed_s", "end_to_end_latency_ms", "late_delivery", "communication_fault", "fault_type"]].copy()
    result["predicted_latency_ms"] = reg_test_pred
    result["late_risk_probability"] = test_prob
    result["predicted_late"] = test_late_pred
    result["communication_fault_probability"] = fault_test_prob
    result["predicted_communication_fault"] = fault_test_pred
    result["anomaly_score"] = test_scores
    result["predicted_anomaly"] = anomaly_pred
    result.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    metrics = {
        "project": "ORBITALINK",
        "dataset_type": "synthetic_simulation_not_real_flight_telemetry",
        "dataset_rows": int(len(df)),
        "split": split_info,
        "regression_validation_comparison": reg_validation,
        "selected_regression_model": best_reg_name,
        "latency_test": {
            "MAE_ms": float(mean_absolute_error(y_test, reg_test_pred)),
            "RMSE_ms": float(np.sqrt(mean_squared_error(y_test, reg_test_pred))),
            "R2": float(r2_score(y_test, reg_test_pred)),
            "median_absolute_error_ms": float(np.median(np.abs(y_test - reg_test_pred))),
        },
        "late_delivery_test": classifier_test_metrics,
        "communication_fault_test": fault_test_metrics,
        "communication_anomaly_test": anomaly_metrics,
        "test_rows": int(len(test_df)),
        "late_rate_test": float(test_df["late_delivery"].mean()),
        "fault_rate_test": float(test_df["communication_fault"].mean()),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({
        "selected_regression_model": best_reg_name,
        "latency_test": metrics["latency_test"],
        "late_delivery_test": {k: v for k, v in classifier_test_metrics.items() if k != "classification_report"},
        "communication_fault_test": {k: v for k, v in fault_test_metrics.items() if k != "classification_report"},
        "communication_anomaly_test": anomaly_metrics,
        "mission_split": split_info,
    }, indent=2))
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train ORBITALINK ML models")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    train(args.data)
