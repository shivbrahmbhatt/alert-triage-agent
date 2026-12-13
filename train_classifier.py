import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data/MachineLearningCVE")
MODEL_DIR = Path("models")
BENIGN_SAMPLE = 300_000  # downsample benign so training is fast and balanced-ish

LABEL_TO_CATEGORY = {
    "BENIGN": "benign",
    "DoS Hulk": "dos",
    "DoS GoldenEye": "dos",
    "DoS slowloris": "dos",
    "DoS Slowhttptest": "dos",
    "DDoS": "ddos",
    "PortScan": "portscan",
    "FTP-Patator": "brute_force",
    "SSH-Patator": "brute_force",
    "Web Attack - Brute Force": "web_attack",
    "Web Attack - XSS": "web_attack",
    "Web Attack - Sql Injection": "web_attack",
    "Bot": "botnet",
    "Infiltration": "infiltration",
    "Heartbleed": "heartbleed",
}


def load_data():
    frames = []
    for csv_file in sorted(DATA_DIR.glob("*.csv")):
        df = pd.read_csv(csv_file, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()]
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["Label"] = data["Label"].astype(str).str.replace("ï¿½", "-", regex=False)
    data["Label"] = data["Label"].str.replace("�", "-", regex=False)
    data["category"] = data["Label"].map(LABEL_TO_CATEGORY)
    data = data.dropna(subset=["category"])
    return data


def main():
    print("Loading data...")
    data = load_data()

    benign = data[data["category"] == "benign"].sample(BENIGN_SAMPLE, random_state=42)
    attacks = data[data["category"] != "benign"]
    data = pd.concat([benign, attacks], ignore_index=True)
    print(f"Training set size: {len(data):,} flows")
    print(data["category"].value_counts().to_string())

    feature_cols = [c for c in data.columns if c not in ("Label", "category")]
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("\nTraining Random Forest (takes a minute or two)...")
    clf = RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    print("\nEvaluating on held-out 20% test set...")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    labels = sorted(y.unique())
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
    print("Confusion matrix (rows = truth, columns = predicted):")
    print(cm.to_string())

    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop 10 most important features:")
    print(importances.head(10).to_string())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "features": feature_cols}, MODEL_DIR / "rf_classifier.joblib")
    print(f"\nSaved model to {MODEL_DIR / 'rf_classifier.joblib'}")


if __name__ == "__main__":
    sys.exit(main())