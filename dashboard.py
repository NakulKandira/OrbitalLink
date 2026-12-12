"""Optional Streamlit dashboard for ORBITALINK (install streamlit first)."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

from config import DATA_PATH, METRICS_PATH, REPORT_DIR
from predict import predict_frame

st.set_page_config(page_title="ORBITALINK Mission Control", page_icon="🛰️", layout="wide")
st.title("ORBITALINK | Space Telemetry Intelligence")
st.caption("Research prototype • synthetic telemetry • not for flight or safety-critical use")

if not METRICS_PATH.exists():
    st.warning("Models and metrics are not available yet. Run `python main.py all` in the project folder first.")
    st.stop()

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
lat = metrics["latency_test"]
late = metrics["late_delivery_test"]
fault = metrics["communication_fault_test"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test latency MAE", f"{lat['MAE_ms']:,.1f} ms")
c2.metric("Late-risk F1", f"{late['f1']:.3f}")
c3.metric("Fault-risk F1", f"{fault['f1']:.3f}")
c4.metric("Held-out test records", f"{metrics['test_rows']:,}")

st.subheader("Model performance")
left, right = st.columns(2)
with left:
    st.write("**Latency regression**")
    st.json(lat)
    chart_path = REPORT_DIR / "latency_actual_vs_predicted.png"
    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)
with right:
    st.write("**Late-delivery and communication-fault classifiers**")
    st.json({"late_delivery": {k: v for k, v in late.items() if k != "classification_report"},
             "communication_fault": {k: v for k, v in fault.items() if k != "classification_report"}})
    for image_name in ["late_delivery_confusion_matrix.png", "communication_fault_confusion_matrix.png", "late_risk_feature_importance.png"]:
        image_path = REPORT_DIR / image_name
        if image_path.exists():
            st.image(str(image_path), use_container_width=True)

st.divider()
st.subheader("Run a prediction on new telemetry")
upload = st.file_uploader("Upload a CSV with all input features from data_dictionary.md", type=["csv"])
if upload is not None:
    try:
        incoming = pd.read_csv(upload)
        predicted = predict_frame(incoming)
        st.dataframe(predicted, use_container_width=True)
        st.download_button("Download prediction results", predicted.to_csv(index=False).encode("utf-8"),
                           file_name="orbitalink_predictions.csv", mime="text/csv")
    except Exception as exc:
        st.error(f"Could not score this CSV: {exc}")

if DATA_PATH.exists():
    st.divider()
    st.subheader("Generated telemetry explorer")
    sample = pd.read_csv(DATA_PATH)
    missions = sorted(sample["mission_id"].unique())
    selected = st.selectbox("Mission", missions)
    view = sample[sample["mission_id"] == selected].copy()
    st.line_chart(view.set_index("mission_elapsed_s")[["snr_db", "link_margin_db", "packet_loss_pct_est"]])
    st.line_chart(view.set_index("mission_elapsed_s")[["end_to_end_latency_ms"]])
    st.dataframe(view.head(100), use_container_width=True)
