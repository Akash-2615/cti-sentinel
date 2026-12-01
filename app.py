import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from capture_traffic import COLUMNS, DATA_DIR, MODEL_DIR, TEST_FILE, load_models
from train_model import main as train_backend_models

st.set_page_config(
    page_title="CTI Sentinel | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_backend_models():
    """Load trained models and preprocessors from the backend."""
    rf, scaler, encoders = load_models()
    iso_path = os.path.join(MODEL_DIR, "isolation_forest.pkl")
    iso = joblib.load(iso_path) if os.path.exists(iso_path) else None
    return rf, iso, scaler, encoders


@st.cache_data
def load_test_dataset():
    """Load the NSL-KDD test dataset used for traffic simulation and evaluation."""
    if not os.path.exists(TEST_FILE):
        return None
    return pd.read_csv(TEST_FILE, names=COLUMNS)


def encode_features(df_features: pd.DataFrame, encoders: dict, scaler) -> np.ndarray:
    """Encode categorical columns safely and apply the fitted StandardScaler."""
    encoded = df_features.copy()
    for col, le in encoders.items():
        known = set(le.classes_)
        if "unknown" not in known:
            le.classes_ = np.append(le.classes_, "unknown")
            known.add("unknown")
        encoded[col] = encoded[col].apply(lambda val: val if val in known else "unknown")
        encoded[col] = le.transform(encoded[col])
    return scaler.transform(encoded)


def predict_packets(features_scaled: np.ndarray, rf, iso, model_mode: str) -> np.ndarray:
    """Return binary predictions (0 = Normal, 1 = Anomaly) for the selected backend model."""
    if model_mode == "Random Forest (Supervised)":
        return rf.predict(features_scaled)
    if model_mode == "Isolation Forest (Unsupervised)":
        if iso is None:
            raise FileNotFoundError("isolation_forest.pkl not found in models/.")
        raw = iso.predict(features_scaled)
        return np.where(raw == -1, 1, 0)
    # Ensemble (RF or Isolation Forest)
    rf_preds = rf.predict(features_scaled)
    if iso is None:
        return rf_preds
    iso_preds = np.where(iso.predict(features_scaled) == -1, 1, 0)
    return np.where((rf_preds == 1) | (iso_preds == 1), 1, 0)


def render_header():
    st.title("🛡️ CTI Sentinel — Network Intrusion & Anomaly Detection")
    st.caption(
        "Fused frontend for `capture_traffic.py` and `train_model.py` using NSL-KDD traffic streams."
    )


def render_sidebar():
    st.sidebar.header("⚙️ Execution Controls")

    model_mode = st.sidebar.selectbox(
        "Detection Engine",
        [
            "Random Forest (Supervised)",
            "Isolation Forest (Unsupervised)",
            "Ensemble (RF + Isolation Forest)",
        ],
    )

    st.sidebar.subheader("Live Stream Settings")
    num_packets = st.sidebar.slider("Packets to Simulate", min_value=10, max_value=250, value=50, step=10)
    delay_sec = st.sidebar.slider("Packet Delay (seconds)", min_value=0.0, max_value=1.0, value=0.15, step=0.05)
    start_row = st.sidebar.number_input("Start Packet Index", min_value=0, max_value=20000, value=0, step=50)

    st.sidebar.divider()
    st.sidebar.subheader("Backend Pipeline")
    if st.sidebar.button("🔄 Retrain Models (train_model.py)", use_container_width=True):
        with st.sidebar.status("Running training pipeline...", expanded=True) as status:
            st.write("Fetching data, preprocessing, and fitting Random Forest & Isolation Forest...")
            train_backend_models()
            st.cache_resource.clear()
            status.update(label="Models retrained and saved!", state="complete")
        st.rerun()

    return model_mode, num_packets, delay_sec, int(start_row)


def render_live_monitor(df: pd.DataFrame, rf, iso, scaler, encoders, model_mode: str, num_packets: int, delay_sec: float, start_row: int):
    st.subheader("📡 Real-Time Traffic Capture Simulation")

    col_btn1, col_btn2, _ = st.columns([1, 1, 4])
    start_stream = col_btn1.button("▶️ Start Capture", type="primary", use_container_width=True)
    clear_stream = col_btn2.button("🗑️ Clear Log", use_container_width=True)

    if clear_stream:
        st.session_state.pop("stream_results", None)

    metrics_placeholder = st.empty()
    chart_col1, chart_col2 = st.columns(2)
    chart1_placeholder = chart_col1.empty()
    chart2_placeholder = chart_col2.empty()
    table_placeholder = st.empty()

    def display_results(records: list[dict]):
        if not records:
            return
        res_df = pd.DataFrame(records)
        total = len(res_df)
        anomalies = int((res_df["Status"] == "ANOMALY DETECTED").sum())
        normal = total - anomalies
        accuracy = (res_df["Match"].sum() / total) * 100.0

        with metrics_placeholder.container():
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Packets Analyzed", total)
            m2.metric("Normal Traffic", normal)
            m3.metric("Anomalies Detected", anomalies, delta=f"{(anomalies / total) * 100:.1f}%", delta_color="inverse")
            m4.metric("Match vs True Label", f"{accuracy:.1f}%")

        with chart1_placeholder.container():
            st.markdown("**Traffic Classification Breakdown**")
            counts = res_df["Status"].value_counts()
            st.bar_chart(counts)

        with chart2_placeholder.container():
            st.markdown("**Top Services Flagged as Anomaly**")
            anom_df = res_df[res_df["Status"] == "ANOMALY DETECTED"]
            if not anom_df.empty:
                st.bar_chart(anom_df["Service"].value_counts().head(8))
            else:
                st.info("No anomalies detected yet in this stream.")

        def highlight_status(val):
            if val == "ANOMALY DETECTED":
                return "background-color: rgba(255, 75, 75, 0.2); color: #ff4b4b; font-weight: 600;"
            return "background-color: rgba(33, 195, 84, 0.15); color: #21c354; font-weight: 600;"

        styled = res_df.iloc[::-1].style.map(highlight_status, subset=["Status"])
        table_placeholder.dataframe(styled, use_container_width=True, height=380)

    if start_stream:
        subset = df.iloc[start_row : start_row + num_packets]
        if subset.empty:
            st.warning("No packets available at the selected start index.")
            return

        feature_cols = [c for c in COLUMNS if c not in ("label", "difficulty")]
        X_scaled = encode_features(subset[feature_cols], encoders, scaler)
        preds = predict_packets(X_scaled, rf, iso, model_mode)

        records = []
        progress = st.progress(0, text="Capturing packets...")

        for idx, ((_, row), pred) in enumerate(zip(subset.iterrows(), preds)):
            true_label = row["label"]
            true_is_anomaly = 0 if true_label == "normal" else 1
            status_label = "ANOMALY DETECTED" if pred == 1 else "NORMAL"

            records.append(
                {
                    "Packet #": start_row + idx + 1,
                    "Time": time.strftime("%H:%M:%S"),
                    "Protocol": row["protocol_type"],
                    "Service": row["service"],
                    "Flag": row["flag"],
                    "Src Bytes": int(row["src_bytes"]),
                    "Dst Bytes": int(row["dst_bytes"]),
                    "Status": status_label,
                    "True Label": true_label,
                    "Match": pred == true_is_anomaly,
                }
            )
            progress.progress((idx + 1) / len(subset), text=f"Analyzing packet {idx + 1}/{len(subset)}...")
            display_results(records)
            if delay_sec > 0:
                time.sleep(delay_sec)

        progress.empty()
        st.session_state["stream_results"] = records
    elif "stream_results" in st.session_state:
        display_results(st.session_state["stream_results"])
    else:
        st.info("Click **Start Capture** to stream simulated packets through the backend detection pipeline.")


def render_evaluation_tab(df: pd.DataFrame, rf, iso, scaler, encoders, model_mode: str):
    st.subheader("📊 Full Test Dataset Evaluation (`KDDTest.txt`)")
    st.write(f"Evaluating **{model_mode}** across **{len(df):,}** test records.")

    if st.button("Run Full Evaluation", type="primary"):
        feature_cols = [c for c in COLUMNS if c not in ("label", "difficulty")]
        X_scaled = encode_features(df[feature_cols], encoders, scaler)
        y_true = df["label"].apply(lambda x: 0 if x == "normal" else 1).to_numpy()
        y_pred = predict_packets(X_scaled, rf, iso, model_mode)

        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true, y_pred, target_names=["Normal (0)", "Anomaly (1)"], output_dict=True
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Overall Accuracy", f"{acc * 100:.2f}%")
        c2.metric("Anomaly Precision", f"{report['Anomaly (1)']['precision'] * 100:.2f}%")
        c3.metric("Anomaly Recall", f"{report['Anomaly (1)']['recall'] * 100:.2f}%")

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Confusion Matrix**")
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Normal", "Actual Anomaly"],
                columns=["Predicted Normal", "Predicted Anomaly"],
            )
            st.dataframe(cm_df, use_container_width=True)

        with col_right:
            st.markdown("**Classification Report**")
            st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)


def render_inspector_tab(df: pd.DataFrame, rf, iso, scaler, encoders, model_mode: str):
    st.subheader("🔍 Single Packet Inspector")
    row_idx = st.number_input(
        "Select Packet Row Index from KDDTest.txt",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1,
    )

    row = df.iloc[int(row_idx)]
    feature_cols = [c for c in COLUMNS if c not in ("label", "difficulty")]
    sample_df = pd.DataFrame([row[feature_cols].to_dict()])

    X_scaled = encode_features(sample_df, encoders, scaler)
    pred = int(predict_packets(X_scaled, rf, iso, model_mode)[0])

    c1, c2, c3 = st.columns(3)
    c1.metric("Model Prediction", "ANOMALY DETECTED" if pred == 1 else "NORMAL")
    c2.metric("True Label", str(row["label"]))
    c3.metric("Protocol / Service / Flag", f"{row['protocol_type']} / {row['service']} / {row['flag']}")

    if hasattr(rf, "predict_proba") and model_mode != "Isolation Forest (Unsupervised)":
        probs = rf.predict_proba(X_scaled)[0]
        st.progress(float(probs[1]), text=f"Random Forest Anomaly Confidence: {probs[1] * 100:.1f}%")

    with st.expander("View All 41 Packet Features"):
        st.dataframe(sample_df.T.rename(columns={0: "Value"}), use_container_width=True)


def main():
    render_header()
    model_mode, num_packets, delay_sec, start_row = render_sidebar()

    try:
        rf, iso, scaler, encoders = get_backend_models()
    except FileNotFoundError as exc:
        st.error(f"Missing model artifacts: {exc}")
        st.info("Click **Retrain Models (train_model.py)** in the sidebar to generate the required `.pkl` files.")
        return

    df = load_test_dataset()
    if df is None:
        st.error(f"Dataset not found at `{TEST_FILE}`.")
        st.info("Click **Retrain Models (train_model.py)** in the sidebar to download the dataset and train models.")
        return

    tab_live, tab_eval, tab_inspect = st.tabs(
        ["📡 Live Traffic Monitor", "📊 Model Evaluation", "🔍 Packet Inspector"]
    )

    with tab_live:
        render_live_monitor(df, rf, iso, scaler, encoders, model_mode, num_packets, delay_sec, start_row)

    with tab_eval:
        render_evaluation_tab(df, rf, iso, scaler, encoders, model_mode)

    with tab_inspect:
        render_inspector_tab(df, rf, iso, scaler, encoders, model_mode)


if __name__ == "__main__":
    main()
