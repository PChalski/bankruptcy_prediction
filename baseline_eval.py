import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

from src.data_loader import get_db_engine

engine = get_db_engine()
df = pd.read_sql("SELECT bankrupt, altman_pred FROM altman_score", engine)

auc = roc_auc_score(df["bankrupt"], df["altman_pred"])
f1 = f1_score(df["bankrupt"], df["altman_pred"])
precision = precision_score(df["bankrupt"], df["altman_pred"])
recall = recall_score(df["bankrupt"], df["altman_pred"])

print("=== Altman Z-Score Baseline ===")
print(f"AUC:      {auc:.4f}")
print(f"F1:       {f1:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:   {recall:.4f}")
print(f"Companies: {len(df)}")
print(f"Bankruptcies: {df['bankrupt'].sum()}")
print(f"Predicted bankrupt: {df['altman_pred'].sum()}")

with open("baseline_results.txt", "w") as f:
    f.write(f"Altman Z-score Benchmark\n")
    f.write(f"AUC: {auc:.4f}\n")
    f.write(f"F1:  {f1:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"Number of companies: {len(df)}\n")
    f.write(f"Number of bankruptcies: {df['bankrupt'].sum()}\n")
    f.write(f"Predicted by Altman Z-score: {df['altman_pred'].sum()}\n")
