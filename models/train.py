import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import mlflow
import mlflow.xgboost
import mlflow.sklearn
import pickle
import json

from src.data_loader import load_data
from config import RANDOM_STATE, MLFLOW_CONFIG

LABEL_COL = "Bankrupt?"


MODEL_PARAMS = {
    "XGBoost": {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 100},
    "RandomForest": {"n_estimators": 100, "max_depth": 10, "class_weight": "balanced"},
    "LogisticRegression": {"max_iter": 1000, "class_weight": "balanced"}
}


def get_models():
    return {
        "XGBoost": xgb.XGBClassifier(**MODEL_PARAMS["XGBoost"], random_state=RANDOM_STATE, verbosity=0),
        "RandomForest": RandomForestClassifier(**MODEL_PARAMS["RandomForest"], random_state=RANDOM_STATE, n_jobs=-1),
        "LogisticRegression": LogisticRegression(**MODEL_PARAMS["LogisticRegression"], random_state=RANDOM_STATE)
    }


def train_models():
    df = load_data()
    X = df.drop(columns=[LABEL_COL]).select_dtypes(include=[np.number])
    y = df[LABEL_COL]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
    mlflow.set_experiment(MLFLOW_CONFIG["experiment_name"])

    for name, model in get_models().items():
        cv_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        cv_f1 = cross_val_score(model, X, y, cv=cv, scoring="f1")
        cv_precision = cross_val_score(model, X, y, cv=cv, scoring="precision")
        cv_recall = cross_val_score(model, X, y, cv=cv, scoring="recall")

        model.fit(X, y)

        results[name] = {
            "cv_auc_mean": float(cv_auc.mean()),
            "cv_auc_std": float(cv_auc.std()),
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std())
        }

        with mlflow.start_run(run_name=f"Train_{name}") as run:
            mlflow.set_tag("mlflow.runName", f"Train_{name}")
            mlflow.set_tag("model_type", name)

            mlflow.log_params({"model": name})
            mlflow.log_params(MODEL_PARAMS[name])
            mlflow.log_metric("cv_auc_mean", cv_auc.mean())
            mlflow.log_metric("cv_f1_mean", cv_f1.mean())
            mlflow.log_metric("cv_precision_mean", cv_precision.mean())
            mlflow.log_metric("cv_recall_mean", cv_recall.mean())

            for fold, (auc, f1) in enumerate(zip(cv_auc, cv_f1)):
                mlflow.log_metrics({f"fold_{fold+1}_auc": auc, f"fold_{fold+1}_f1": f1})

            if name == "XGBoost":
                mlflow.xgboost.log_model(model, name="model")
            elif name == "RandomForest":
                mlflow.sklearn.log_model(model, name="model")
            elif name == "LogisticRegression":
                mlflow.sklearn.log_model(model, name="model")

            if name == "XGBoost":
                importance_df = pd.DataFrame({"feature": X.columns, "importance": model.feature_importances_})
                importance_df = importance_df.sort_values("importance", ascending=False)
                importance_df.to_csv("models/feature_importance.csv", index=False)
                mlflow.log_artifact("models/feature_importance.csv")
                mlflow.log_param("top_features", ",".join(importance_df.head(10)["feature"].tolist()))

            mlflow.log_param("n_folds", 5)
            mlflow.log_param("n_samples", len(X))
            mlflow.log_param("n_features", len(X.columns))

        with open(f"models/{name}_model.pkl", "wb") as f:
            pickle.dump(model, f)

    with open("models/results.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    train_models()