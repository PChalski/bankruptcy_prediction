import pandas as pd
from sqlalchemy import create_engine
from config import DB_CONFIG


def get_db_engine():
    return create_engine(
        f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@"
        f"{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    )


def load_from_db(query):
    engine = get_db_engine()
    return pd.read_sql(query, engine)


def load_raw_data():
    df = pd.read_csv("data/data.csv")
    df.columns = df.columns.str.strip()
    return df


def get_altman_view():
    query = "SELECT bankrupt, altman_pred FROM altman_score"
    return load_from_db(query)