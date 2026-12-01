import os
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import numpy as np

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# URL for a smaller subset of NSL-KDD (for demo purposes)
# 20 Percent training set and full test set
TRAIN_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B_20Percent.txt"
TEST_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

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

def download_data(url, filename):
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        print(f"Downloading {filename}...")
        response = requests.get(url)
        with open(filepath, 'wb') as f:
            f.write(response.content)
        print(f"Downloaded {filename}.")
    return filepath

def preprocess_data(df):
    # Separate features and target
    X = df.drop(['label', 'difficulty'], axis=1)
    # Binary classification: normal vs anomaly
    y = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    
    # Categorical features
    cat_cols = ['protocol_type', 'service', 'flag']
    
    # Encoding categorical features
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
    
    return X, y, encoders

def main():
    print("Fetching data...")
    train_file = download_data(TRAIN_URL, "KDDTrain_20Percent.txt")
    test_file = download_data(TEST_URL, "KDDTest.txt")
    
    print("Loading data...")
    train_df = pd.read_csv(train_file, names=COLUMNS)
    test_df = pd.read_csv(test_file, names=COLUMNS)
    
    print("Preprocessing data...")
    X_train, y_train, train_encoders = preprocess_data(train_df)
    X_test, y_test, _ = preprocess_data(test_df)
    
    # Ensure test set has same columns/encoding as train (simplified for demo)
    for col, le in train_encoders.items():
        # Handle unseen labels in test set
        X_test[col] = X_test[col].apply(lambda x: x if x in le.classes_ else 'unknown')
        if 'unknown' not in le.classes_:
            le.classes_ = np.append(le.classes_, 'unknown')
        X_test[col] = le.transform(X_test[col])
        
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    print("Training Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    
    print("Evaluating Random Forest...")
    rf_preds = rf.predict(X_test_scaled)
    print(classification_report(y_test, rf_preds))
    print(confusion_matrix(y_test, rf_preds))
    
    # Train Isolation Forest (Unsupervised)
    print("Training Isolation Forest...")
    # Assume ~20% contamination for demonstration, or use default
    iso = IsolationForest(contamination=0.1, random_state=42, n_jobs=-1)
    iso.fit(X_train_scaled)
    
    # Save models and preprocessors
    print("Saving models...")
    joblib.dump(rf, os.path.join(MODEL_DIR, "random_forest.pkl"))
    joblib.dump(iso, os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(train_encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
    print("Done.")

if __name__ == "__main__":
    main()
