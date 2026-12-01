import os
import time
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

MODEL_DIR = "models"
DATA_DIR = "data"
TEST_FILE = os.path.join(DATA_DIR, "KDDTest.txt")

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

def load_models():
    print("Loading models and preprocessing pipelines...")
    rf = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    return rf, scaler, encoders

def simulate_real_time_capture(rf, scaler, encoders):
    print("Starting simulated real-time network traffic capture...")
    
    if not os.path.exists(TEST_FILE):
        print(f"Test file not found: {TEST_FILE}. Please run train_model.py first.")
        return
        
    df = pd.read_csv(TEST_FILE, names=COLUMNS)
    
    print("Capturing packets (simulated)...\n")
    
    # Iterate through the first 50 rows to simulate incoming packets
    for index, row in df.head(50).iterrows():
        # Feature extraction
        packet_data = row.drop(['label', 'difficulty']).to_dict()
        true_label = row['label']
        
        # Preprocessing
        processed_data = packet_data.copy()
        
        for col, le in encoders.items():
            val = processed_data[col]
            if val not in le.classes_:
                val = 'unknown'
                if 'unknown' not in le.classes_:
                     le.classes_ = np.append(le.classes_, 'unknown')
            processed_data[col] = le.transform([val])[0]
            
        features = pd.DataFrame([processed_data])
        features_scaled = scaler.transform(features)
        
        # Inference
        prediction = rf.predict(features_scaled)[0]
        
        # Logging
        status = "NORMAL" if prediction == 0 else "ANOMALY DETECTED"
        color = "\033[92m" if prediction == 0 else "\033[91m"
        reset = "\033[0m"
        
        print(f"[{time.strftime('%H:%M:%S')}] Packet {index+1:03d} | Protocol: {packet_data['protocol_type']:<4} | "
              f"Service: {packet_data['service']:<8} | Flag: {packet_data['flag']:<4} => {color}{status}{reset} "
              f"(True Label: {true_label})")
              
        time.sleep(0.5) # Simulate time delay between packets

def main():
    try:
        rf, scaler, encoders = load_models()
        simulate_real_time_capture(rf, scaler, encoders)
    except FileNotFoundError as e:
         print(f"Error: {e}")
         print("Please ensure you have run 'train_model.py' to train the models and create preprocessing files.")

if __name__ == "__main__":
    main()
