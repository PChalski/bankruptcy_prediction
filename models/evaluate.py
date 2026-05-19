import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pickle
import pandas as pd
import webbrowser
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import numpy as np

from src.data_loader import load_data, calculate_altman
from config import TEST_SIZE, RANDOM_STATE, MLFLOW_CONFIG
from models.train import LABEL_COL


def plot_feature_importance(model, model_name, X, save_path):
    importance = None

    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_).flatten()

    if importance is not None:
        top_idx = np.argsort(importance)[::-1][:15]
        top_features = [X.columns[i] for i in top_idx]
        top_values = importance[top_idx]

        plt.figure(figsize=(10, 8))
        sns.barplot(x=top_values, y=top_features, palette="viridis")
        plt.title(f"Top 15 Features - {model_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        return save_path
    return None


def evaluate_single_model(model_name, X_train, X_test, y_train, y_test, df, X):
    with open(f"models/{model_name}_model.pkl", "rb") as f:
        model = pickle.load(f)

    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    with mlflow.start_run(run_name=f"Evaluate_{model_name}"):
        mlflow.set_tag("mlflow.runName", f"Evaluate_{model_name}")
        mlflow.set_tag("model_type", model_name)
        mlflow.set_tag("stage", "evaluation")

        mlflow.log_metrics({
            "test_auc": auc,
            "test_f1": f1,
            "test_precision": precision,
            "test_recall": recall,
            "test_tn": int(cm[0,0]),
            "test_fp": int(cm[0,1]),
            "test_fn": int(cm[1,0]),
            "test_tp": int(cm[1,1])
        })

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Not Bankrupt", "Bankrupt"],
                    yticklabels=["Not Bankrupt", "Bankrupt"])
        plt.title(f"Confusion Matrix - {model_name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(f"models/{model_name}_confusion.png", dpi=150)
        plt.close()
        mlflow.log_artifact(f"models/{model_name}_confusion.png")

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}", linewidth=2, color="#2ecc71")
        plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
        plt.fill_between(fpr, tpr, alpha=0.2, color="#2ecc71")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve - {model_name}")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f"models/{model_name}_roc.png", dpi=150)
        plt.close()
        mlflow.log_artifact(f"models/{model_name}_roc.png")

        imp_path = f"models/{model_name}_features.png"
        if plot_feature_importance(model, model_name, X, imp_path):
            mlflow.log_artifact(imp_path)

        altman_pred, _ = calculate_altman(df.iloc[X_test.index])
        auc_altman = roc_auc_score(y_test.values, altman_pred.values)
        f1_altman = f1_score(y_test.values, altman_pred.values)

        mlflow.log_metrics({
            "altman_auc": auc_altman,
            "altman_f1": f1_altman,
            "auc_improvement": auc - auc_altman,
            "f1_improvement": f1 - f1_altman
        })

        mlflow.log_param("test_size", TEST_SIZE)

    return {"model": model_name, "auc": auc, "f1": f1, "precision": precision, "recall": recall}


def plot_all_features_comparison(model_names, X):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    colors = ["#2ecc71", "#3498db", "#9b59b6"]
    importance_dict = {}

    for idx, model_name in enumerate(model_names):
        with open(f"models/{model_name}_model.pkl", "rb") as f:
            model = pickle.load(f)

        importance = None
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_).flatten()

        if importance is not None:
            importance_dict[model_name] = dict(zip(X.columns, importance))
            top_idx = np.argsort(importance)[::-1][:10]
            top_features = [X.columns[i] for i in top_idx]
            top_values = importance[top_idx]

            axes[idx].barh(range(len(top_features)), top_values[::-1], color=colors[idx])
            axes[idx].set_yticks(range(len(top_features)))
            axes[idx].set_yticklabels(top_features[::-1])
            axes[idx].set_title(f"{model_name} - Top 10 Features")
            axes[idx].set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig("models/all_features_comparison.png", dpi=150)
    plt.close()
    return "models/all_features_comparison.png"


def evaluate_all():
    with open("models/results.json", "r") as f:
        results = json.load(f)

    df = load_data()
    X = df.drop(columns=[LABEL_COL]).select_dtypes(include=[np.number])
    y = df[LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
    mlflow.set_experiment(MLFLOW_CONFIG["experiment_name"])

    model_names = list(results.keys())
    all_results = []

    print("Evaluating models...")
    for model_name in model_names:
        result = evaluate_single_model(model_name, X_train, X_test, y_train, y_test, df, X)
        all_results.append(result)

    print("Creating feature comparison plot...")
    comparison_path = plot_all_features_comparison(model_names, X)

    mlflow.end_run()
    with mlflow.start_run(run_name="Summary_Comparison"):
        mlflow.log_artifact(comparison_path)

        results_df = pd.DataFrame(all_results)
        results_df.to_csv("models/evaluation_summary.csv", index=False)
        mlflow.log_artifact("models/evaluation_summary.csv")

        for r in all_results:
            mlflow.log_metrics({
                f"{r['model']}_auc": r['auc'],
                f"{r['model']}_f1": r['f1']
            })

    webbrowser.open("http://127.0.0.1:5000")


if __name__ == "__main__":
    evaluate_all()