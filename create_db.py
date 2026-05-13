import pandas as pd

df = pd.read_csv('data/data.csv')
df.columns = df.columns.str.strip()

from sqlalchemy import create_engine
engine = create_engine('postgresql://user:password@localhost:5432/bankruptcy')

df.to_sql('finances', engine, if_exists='replace', index=False)