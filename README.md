# CTI Sentinel — Network Intrusion & Anomaly Detection

A Cyber Threat Intelligence (CTI) network intrusion and anomaly detection system trained on the **NSL-KDD** dataset, featuring both a CLI traffic simulator and a fused **Streamlit** web dashboard.

## Features

- **Model Training Pipeline (`train_model.py`)**
  - Downloads and preprocesses NSL-KDD (`KDDTrain_20Percent.txt` and `KDDTest.txt`).
  - Trains a **Random Forest Classifier** (supervised) and an **Isolation Forest** (unsupervised).
  - Saves trained models, `StandardScaler`, and `LabelEncoder` artifacts into `models/`.
- **CLI Traffic Simulator (`capture_traffic.py`)**
  - Loads saved models and preprocessors from `models/`.
  - Simulates real-time packet capture from `data/KDDTest.txt` and logs normal vs. anomaly predictions.
- **Streamlit Frontend (`app.py`)**
  - **Live Traffic Monitor**: Real-time packet streaming with KPI metrics, classification charts, protocol breakdown, and live packet feed.
  - **Model Evaluation**: Full `KDDTest.txt` evaluation with accuracy, precision/recall, confusion matrix, and classification report.
  - **Single Packet Inspector**: Interactive form to inspect or customize individual packets and test model predictions.
  - **Backend Controls**: Switch between Random Forest, Isolation Forest, or Ensemble mode, and retrain models directly from the sidebar.

## Project Structure

```text
.
├── app.py               # Streamlit frontend fused with backend pipelines
├── capture_traffic.py   # CLI simulated real-time packet capture & inference
├── train_model.py       # NSL-KDD download, preprocessing, and model training
├── requirements.txt     # Python dependencies
├── data/                # NSL-KDD train/test datasets
└── models/              # Saved .pkl models, scaler, and encoders
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Train Models (Optional if `models/` already exists)
```bash
.venv/bin/python train_model.py
```

### 2. Run the Streamlit Dashboard
```bash
.venv/bin/streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

### 3. Run the CLI Traffic Simulator
```bash
.venv/bin/python capture_traffic.py
```
