import pandas as pd
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score, f1_score

engine = create_engine('postgresql://user:pass@127.0.0.1:5432/bankruptcy')

query = "SELECT bankrupt, altman_pred FROM altman_score"
df = pd.read_sql(query, engine)

auc = roc_auc_score(df['bankrupt'], df['altman_pred'])
f1 = f1_score(df['bankrupt'], df['altman_pred'])

with open('baseline_results.txt', 'w') as f:
    f.write(f"Altman Z-score Benchmark\n")
    f.write(f"AUC: {auc:.4f}\n")
    f.write(f"F1:  {f1:.4f}\n")
    f.write(f"Number of companies: {len(df)}\n")
    f.write(f"Number of bankruptcies: {df['bankrupt'].sum()}\n")
    f.write(f"Predicted by Altman Z-score: {df['altman_pred'].sum()}\n")
