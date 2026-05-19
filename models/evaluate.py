import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pickle
import webbrowser
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import numpy as np

from src.data_loader import load_data, calculate_altman
from config import TEST_SIZE, RANDOM_STATE, MLFLOW_CONFIG
from models.train import LABEL_COL


def evaluate_model(model_name="XGBoost"):
    mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
    mlflow.set_experiment(MLFLOW_CONFIG["experiment_name"])

    with open("models/results.json", "r") as f:
        results = json.load(f)

    for name, res in results.items():
        mlflow.log_metric(f"cv_auc_{name}", res["cv_auc_mean"])
        mlflow.log_metric(f"cv_f1_{name}", res["cv_f1_mean"])

    df = load_data()
    X = df.drop(columns=[LABEL_COL]).select_dtypes(include=[np.number])
    y = df[LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    with open(f"models/{model_name}_model.pkl", "rb") as f:
        model = pickle.load(f)

    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)
    mlflow.log_metrics({
        "test_auc": auc,
        "test_f1": f1,
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "cm_tn": cm[0,0],
        "cm_fp": cm[0,1],
        "cm_fn": cm[1,0],
        "cm_tp": cm[1,1]
    })

    if model_name == "XGBoost":
        top_idx = np.argsort(model.feature_importances_)[::-1][:15]
        top_features = [X.columns[i] for i in top_idx]
        top_importance = model.feature_importances_[top_idx]

        plt.figure(figsize=(10, 8))
        sns.barplot(x=top_importance, y=top_features)
        plt.title("Top 15 Feature Importances - XGBoost")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig("models/feature_importance.png", dpi=150)
        plt.close()
        mlflow.log_artifact("models/feature_importance.png")

    altman_pred, _ = calculate_altman(df.iloc[X_test.index])
    auc_altman = roc_auc_score(y_test.values, altman_pred.values)
    f1_altman = f1_score(y_test.values, altman_pred.values)

    mlflow.log_metrics({
        "altman_auc": auc_altman,
        "altman_f1": f1_altman,
        "auc_vs_altman": auc - auc_altman,
        "f1_vs_altman": f1 - f1_altman
    })

    print(f"XGBoost AUC: {auc:.4f} | Altman AUC: {auc_altman:.4f} | Delta: {auc - auc_altman:+.4f}")

    webbrowser.open(f"http://127.0.0.1:5000")


if __name__ == "__main__":
    evaluate_model("XGBoost")