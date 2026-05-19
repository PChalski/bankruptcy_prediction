# Company Bankruptcy Prediction

ML project predicting company bankruptcy using financial ratios. Compares XGBoost, Random Forest, and Logistic Regression against Altman Z-Score baseline.

Dataset source : https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Start MLflow (terminal 1)
mlflow ui --port 5000

# Train models (terminal 2)
python models/train.py

# Evaluate + compare with Altman
python models/evaluate.py
```

## Project Structure

```
├── config.py           # Configuration
├── requirements.txt    # Dependencies
├── data/
│   └── data.csv       # Dataset
├── src/
│   └── data_loader.py # Data loading + Altman calculation
└── models/
    ├── train.py       # Train XGB, RF, LR
    └── evaluate.py    # Metrics, comparison
```

## Results

- 5-fold cross-validation
- Metrics: AUC, F1, Precision, Recall, Confusion Matrix
- Comparison: ML models vs Altman Z-Score baseline