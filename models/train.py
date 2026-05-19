import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import mlflow
import mlflow.xgboost
import pickle
import json

from src.data_loader import load_data
from config import RANDOM_STATE, MLFLOW_CONFIG

LABEL_COL = "Bankrupt?"


def get_models():
    return {
        "XGBoost": xgb.XGBClassifier(
            max_depth=6,
            learning_rate=0.1,
            n_estimators=100,
            objective="binary:logistic",
            random_state=RANDOM_STATE,
            verbosity=0
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }


def train_models():
    df = load_data()
    X = df.drop(columns=[LABEL_COL]).select_dtypes(include=[np.number])
    y = df[LABEL_COL]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
    mlflow.set_experiment(MLFLOW_CONFIG["experiment_name"])

    best_score = 0
    best_name = ""

    for name, model in get_models().items():
        cv_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        cv_f1 = cross_val_score(model, X, y, cv=cv, scoring="f1")

        model.fit(X, y)

        results[name] = {
            "cv_auc_mean": cv_auc.mean(),
            "cv_auc_std": cv_auc.std(),
            "cv_f1_mean": cv_f1.mean(),
            "cv_f1_std": cv_f1.std()
        }

        with mlflow.start_run(run_name=f"Train_{name}"):
            mlflow.log_params({"model": name})
            mlflow.log_metric("cv_auc_mean", cv_auc.mean())
            mlflow.log_metric("cv_f1_mean", cv_f1.mean())

            if name == "XGBoost":
                mlflow.xgboost.log_model(model, name="model")

        with open(f"models/{name}_model.pkl", "wb") as f:
            pickle.dump(model, f)

        if cv_auc.mean() > best_score:
            best_score = cv_auc.mean()
            best_name = name

    with open("models/results.json", "w") as f:
        json.dump(results, f)

    print(f"Best: {best_name} (AUC: {best_score:.4f})")


if __name__ == "__main__":
    train_models()