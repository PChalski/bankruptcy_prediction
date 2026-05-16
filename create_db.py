import pandas as pd
from sqlalchemy import create_engine

from config import DB_CONFIG

df = pd.read_csv("data/data.csv")
df.columns = df.columns.str.strip()

engine = create_engine(
    f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@"
    f"{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)

df.to_sql("finances", engine, if_exists="replace", index=False)

print(f"Imported {len(df)} rows to 'finances' table")