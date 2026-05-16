import os

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 5432,
    "user": "user",
    "password": "password",
    "database": "bankruptcy"
}

MLFLOW_CONFIG = {
    "tracking_uri": "http://127.0.0.1:5000",
    "experiment_name": "Bankruptcy Prediction"
}

DATA_PATH = "data/data.csv"

TEST_SIZE = 0.2
RANDOM_STATE = 42