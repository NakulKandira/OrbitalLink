# ORBITALINK — ML-Based Space Telemetry Delay Prediction & Communication Failure Detection

ORBITALINK is an educational aerospace-ML prototype that predicts end-to-end spacecraft telemetry delivery latency, estimates the probability of breaching a latency service-level threshold, and flags unusual communication-link behaviour.

> **Safety and validity:** This is a research/portfolio simulation, not a flight-qualified system. The included data is synthetic. Do not use its predictions to operate, certify, or make safety-critical decisions about a rocket, spacecraft, ground station, or mission.

## 1. Problem statement

A launch vehicle or spacecraft generates timestamped telemetry packets onboard. Those packets must traverse a space communication link, a receiving ground station or relay, and the ground data network before they are available to mission operations. Delivery can be delayed by propagation distance, scheduled contact gaps, degraded signal quality, retransmissions, queueing, congestion, and ground processing.

The system should answer three questions:

1. **How long will this telemetry batch take to become available at the ground system?** (latency regression)
2. **What is the probability that delivery will breach the configured latency SLA?** (late-delivery classification)
3. **Does the current link state look abnormal compared with nominal operating conditions?** (unsupervised anomaly detection)

This is a decision-support tool for monitoring and investigation. It does not command the vehicle or replace communication-system engineering.

## 2. Why the problem is realistic

Space communication is not always a continuous point-to-point connection. Missions may use direct-to-Earth ground stations, relay satellites, or store-and-forward delivery. Contact windows, path distance, signal quality, link margin, channel coding, error detection, ground-station queues, and buffering all matter. The project uses simplified versions of these factors to build a testable ML environment.

See `research_notes.md` for the external technical grounding and caveats.

## 3. ML tasks and algorithms

| Task | Model | Output | Evaluation |
|---|---|---|---|
| Latency estimation | Extra Trees Regressor vs Random Forest Regressor; choose on validation RMSE | Predicted latency in ms | MAE, RMSE, R², median absolute error |
| Late-delivery risk | Random Forest Classifier with class balancing and validation-selected F1 threshold | Probability of exceeding the configured SLA | Precision, recall, F1, ROC-AUC, confusion matrix |
| Known communication-fault risk | Class-balanced Random Forest Classifier; threshold chosen with validation F2 | Probability of a simulated communication disturbance | Precision, recall, F1, F2, ROC-AUC |
| Novelty / anomaly detection | Isolation Forest trained on nominal records only | Anomaly score and anomaly flag | Precision, recall, F1, nominal false-positive rate |

The regression target is trained in log space to reduce the influence of extreme contact-wait values. The final prediction is converted back to milliseconds.

## 4. Dataset design

The generator creates 12 simulated missions with 1,400 rows per mission by default (16,800 rows total). Each row represents a telemetry packet batch at a nominal two-second sample interval. It simulates vehicle state, link geometry, contact availability, relay state, SNR, link margin, packet error/loss estimates, queue depth, station load, buffer occupancy and processing effects. It injects four classes of communication disturbance to create held-out evaluation labels.

**The data is not captured from an actual rocket or NASA mission.** It is a reproducible synthetic testbed built to demonstrate the modelling workflow. The complete schema, units, target definitions and leakage rules are in `data_dictionary.md`.

### Important target definition

`end_to_end_latency_ms` represents a simplified sum of propagation, packet serialization, queue waiting, retransmission overhead, ground processing, contact waiting and jitter. `late_delivery` is 1 if that simulated end-to-end latency exceeds `LATE_SLA_MS = 60000` (60 seconds) by default. This is a demonstration threshold for a buffered/store-and-forward delivery scenario, not a universal aerospace standard or a suitable target for every launch phase. A real-time ascent profile could require a much tighter, phase-specific SLA. Change the configuration and retrain for the mission profile being studied.

## 5. Project structure

```text
ORBITALINK/
├── config.py                  # Paths, model features and SLA configuration
├── generate_data.py           # Reproducible synthetic telemetry generator
├── features.py                # Preprocessing pipelines
├── train.py                   # Mission-wise split, model comparison and evaluation
├── predict.py                 # Inference for a telemetry CSV
├── dashboard.py               # Optional Streamlit mission-control interface
├── main.py                    # Pipeline command-line entry point
├── data/
│   └── telemetry_dataset.csv  # Generated dataset
├── models/                    # Saved trained models and metadata
├── reports/
│   ├── metrics.json
│   ├── test_predictions.csv
│   ├── latency_actual_vs_predicted.png
│   ├── late_delivery_confusion_matrix.png
│   ├── communication_fault_confusion_matrix.png
│   └── late_risk_feature_importance.png
├── data_dictionary.md
├── research_notes.md
├── PROJECT_PROPOSAL.md
├── MODEL_CARD.md
└── requirements.txt
```

## 6. Setup and execution

Python 3.10+ is recommended.

```bash
cd ORBITALINK
python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the complete pipeline (generates the CSV, trains all models, saves plots and metrics):
```bash
python main.py all
```

Run the integrity tests:
```bash
python -m unittest discover -s tests -v
```

Or run stages separately:
```bash
python main.py generate
python main.py train
python predict.py --demo-row
```

Predict on your own telemetry-feature CSV:
```bash
python predict.py --input my_telemetry_batch.csv --output prediction_output.csv
```

Launch the optional dashboard:
```bash
streamlit run dashboard.py
```

The input CSV must include every feature listed in `MODEL_FEATURES` in `config.py`. It must not need the target columns. Missing values in supported columns are imputed by the preprocessing pipeline; required feature columns must still be present.

## 7. How to interpret the output

- `predicted_latency_ms`: estimated generation-to-ground-availability delay.
- `late_risk_probability`: classifier probability of breaching the configured SLA.
- `communication_fault_probability`: supervised probability of one of the simulated communication disturbances.
- `predicted_late`: 1 if `late_risk_probability` exceeds the threshold selected on validation missions.
- `predicted_communication_fault`: 1 if `communication_fault_probability` exceeds its recall-weighted validation threshold.
- `communication_anomaly_score`: lower scores indicate more unusual observations relative to nominal training data.
- `predicted_communication_anomaly`: anomaly flag based on a validation-calibrated threshold.
- `system_recommendation`: plain-language monitoring hint, not an operational command.

## 8. Validation strategy

The dataset is split by complete mission IDs in chronological order. This prevents the same mission's highly correlated samples from leaking into both training and test sets. Model selection and threshold tuning use the validation missions only. The final metrics are calculated on held-out test missions.

Do not judge this project only by accuracy. Late-delivery and anomaly labels can be imbalanced, so precision, recall, F1, ROC-AUC, false-positive rate, and the confusion matrix matter. Regression MAE/RMSE should be interpreted alongside the latency distribution.

## 9. Research limitations

- The trajectory, link geometry, RF propagation, contact schedule, error rates and queueing model are simplified approximations.
- The synthetic labels are generated from the simulator's own assumptions. Excellent scores on this dataset do not prove performance on a real mission.
- Sensor measurements, ground-network logs and packet timestamps from a real system would be required for external validation.
- The current project predicts from a single observation row. A stronger follow-up would build rolling-window sequence features and compare temporal models such as LSTM/GRU or Temporal Convolutional Networks.
- The current Isolation Forest has limited detection recall on the simulated held-out missions; treat it as an exploratory novelty signal, not the primary communication-fault alert.
- A real deployment needs clock synchronization, missing-packet semantics, telemetry packet sequence IDs, calibrated uncertainty estimates, drift monitoring, robust cybersecurity and a human-reviewed alert workflow.

## 10. Extensions that would make this research stronger

1. Replace the single demonstration SLA with mission-phase-specific service levels (for example, stricter limits during ascent and more tolerant limits for buffered science data).
2. Add a rolling-window forecasting task: predict latency risk 10, 30 and 60 seconds ahead.
3. Compare gradient boosting (XGBoost/LightGBM/CatBoost) and sequence models (LSTM/GRU) against tree baselines.
4. Add calibrated probability estimates and prediction intervals, not only point estimates.
5. Add feature-attribution explanations (SHAP) to explain each alert.
6. Expand the included Streamlit dashboard with alert timelines, station filters, model explanations and anomaly drill-down.
7. Validate a separate anomaly-detection branch against NASA SMAP/MSL telemetry. That dataset is useful for spacecraft telemetry-channel anomalies, but it does not provide the packet source/arrival timestamps needed to train this project's latency target.

## 11. Suggested academic title

**“A Machine Learning Framework for Predictive Spacecraft Telemetry Latency Estimation and Communication Anomaly Detection”**

This title is more precise than claiming that the model prevents rocket communication failures.
# OrbitalLink
