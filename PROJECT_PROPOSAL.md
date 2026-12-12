# ORBITALINK — Project Proposal

## Proposed title
**A Machine Learning Framework for Predictive Spacecraft Telemetry Latency Estimation and Communication Anomaly Detection**

## Abstract
Space vehicles continuously generate telemetry that must be transported through a space communication link and ground-data infrastructure before it can be consumed by mission operations. End-to-end availability can be affected by propagation distance, intermittent ground-station visibility, relay availability, signal degradation, packet errors, retransmission overhead, network congestion, buffering and processing queues. Traditional threshold monitoring can identify a delay after it has occurred, but it may not provide an early estimate of how long delivery will take or whether the current communication state is becoming abnormal. ORBITALINK proposes a machine-learning decision-support pipeline that estimates telemetry delivery latency, predicts the probability of breaching a configurable delivery-time service level, classifies known communication disturbances and scores observations for novel behaviour. The prototype uses a reproducible synthetic telemetry generator informed by space-communication concepts, mission-wise model validation and an optional mission-control dashboard. The work is explicitly a research simulation; real operational validation would require timestamped spacecraft and ground-network logs.

## 1. Problem statement
A spacecraft generates telemetry at time `t_generated`. The data is received and made usable by mission operations at `t_available`. The delivery latency is:

`end_to_end_latency = t_available - t_generated`

This delay is not necessarily equal to radio propagation time. It can include waiting for a communication contact, data transmission, retransmission, ground-side queueing, decoding and processing. The research problem is to estimate this end-to-end delay from information available at or near packet generation, and to flag conditions likely to degrade delivery.

## 2. Aim
Develop and evaluate a machine-learning framework that predicts spacecraft telemetry delivery delay and communication-health risk using engineering-inspired link, contact, spacecraft and ground-network features.

## 3. Objectives
1. Design a telemetry data schema representing spacecraft state, link quality, relay/contact state and ground-network load.
2. Generate a labelled, reproducible synthetic dataset with injected communication disturbances.
3. Train and compare tree-based regression models for continuous latency estimation.
4. Train a probability classifier for late-delivery SLA breaches.
5. Train a fault-risk classifier for known communication disturbances and an Isolation Forest for novelty detection.
6. Evaluate generalization on missions excluded from training and validation.
7. Expose inference results through a command-line interface and optional dashboard.
8. Document the limits of synthetic evaluation and define a pathway to real mission data.

## 4. Research questions
- Which link and ground-system variables carry the strongest predictive signal for end-to-end telemetry delay?
- How accurately can a model distinguish on-time and late telemetry under a configured delivery SLA?
- Can supervised models identify known injected communication disturbances on missions not observed during training?
- How does unsupervised novelty detection compare with supervised fault classification?
- How much does performance change when evaluation is performed on unseen missions rather than a random row split?

## 5. Scope and assumptions
The prototype models a simplified launch/spacecraft mission communication scenario. It uses mission phase, altitude, velocity, path distance, elevation, direct/relay contact availability, time to next scheduled contact, SNR, link margin, packet loss estimate, antenna pointing error, packet size, channel bandwidth, station load, queue depth and buffer occupancy.

The project does not model the rocket's flight-control loop, certify RF link budgets, recreate a specific launch vehicle, or issue commands. It is a ground-side analytics prototype. The default 60-second late-delivery threshold is a demonstration setting for buffered/store-and-forward delivery. A real mission would define service levels by mission phase, data criticality and system architecture.

## 6. Dataset and labels
The generator creates 12 missions × 1,400 rows = 16,800 rows, sampled at a nominal two-second interval. It injects four disturbances: RF interference, antenna mispointing, ground-station congestion and relay outage. The main targets are:

- `end_to_end_latency_ms`: continuous generation-to-ground-availability delay.
- `late_delivery`: latency exceeds the configurable SLA.
- `communication_fault`: whether a disturbance was injected; used only as the supervised fault-classification target and anomaly-detector evaluation label.
- `fault_type`: category of the injected disturbance; explanatory metadata, not a model feature.

All data are synthetic. The generator and schema are fully described in `generate_data.py` and `data_dictionary.md`.

## 7. Proposed methodology

### Data generation and preparation
Generate realistic-shaped, noisy mission traces. Add missing-value handling and categorical encoding in the model pipeline. Keep target and evaluation-only columns out of the feature matrix. Split by complete mission IDs in chronological order.

### Model A — latency regression
Compare Extra Trees Regressor and Random Forest Regressor. Train against log-transformed latency to reduce extreme-tail domination. Choose the model on validation RMSE; report MAE, RMSE, R² and median absolute error on held-out missions.

### Model B — late-delivery classification
Train a class-balanced Random Forest classifier using the engineering and network features. Select the decision threshold on validation missions. Report precision, recall, F1, ROC-AUC and the confusion matrix on test missions.

### Model C — communication-disturbance classification
Train a separate class-balanced Random Forest to estimate the probability of an injected communication disturbance. Select its threshold using validation F2 to emphasize recall in an early-warning setting. Report precision and false negatives as well as recall and F1; a high precision alone is not sufficient for a monitoring system.

### Model D — novelty detection
Fit an Isolation Forest on nominal training records only. Set its threshold using normal validation observations and evaluate against the injected fault labels. This detector is exploratory and is not treated as the authoritative fault alarm.

## 8. Evaluation design
The default split is mission-wise: 7 training missions, 2 validation missions and 3 held-out test missions. This avoids placing adjacent, highly correlated telemetry rows from the same mission in both training and test sets. The test set is used once for final reporting, not for hyperparameter or threshold selection.

## 9. Expected contribution
The main contribution is an integrated, explainable-by-design monitoring workflow that combines latency regression, SLA-risk classification and communication fault/novelty detection. The project also demonstrates why mission-wise validation and explicit timestamp definitions matter in aerospace telemetry analytics.

## 10. Limitations and future work
The generated labels arise from the simulator's own simplified equations. Good metrics on this dataset do not establish readiness for actual spacecraft operations. Future work should replace synthetic labels with mission-approved packet source/receive timestamps, ground-station and network logs, and contact-plan data. It should then add rolling-window sequence models (LSTM/GRU/TCN), uncertainty estimates, probability calibration, concept-drift monitoring, SHAP-based explanations and phase-specific delivery SLAs.

## 11. Academic integrity and safety statement
The dataset and results must be described as synthetic/simulated. Do not describe the reported scores as NASA-validated, flight-tested, or real-world rocket performance. The system is a non-operational academic prototype and must not be connected to vehicle command or safety-critical control systems.
