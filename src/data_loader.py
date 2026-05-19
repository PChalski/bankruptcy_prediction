import pandas as pd
import numpy as np


def load_data():
    df = pd.read_csv("data/data.csv")
    df.columns = df.columns.str.strip()
    return df


def calculate_altman(df):
    assets_ratio = df["Current Assets/Total Assets"]
    liability_to_assets = df["Current Liability to Assets"]
    retained_earning_to_assets = df["Retained Earnings to Total Assets"]
    ebit_to_assets = df["ROA(C) before interest and depreciation before interest"]
    equity_to_liabilities = df["Equity to Liability"]
    asset_turnover = df["Total Asset Turnover"]

    z_score = (
        1.2 * (assets_ratio - liability_to_assets) +
        1.4 * retained_earning_to_assets +
        3.3 * ebit_to_assets +
        0.6 * equity_to_liabilities +
        1.0 * asset_turnover
    )

    altman_pred = (z_score < 1.81).astype(int)
    return altman_pred, z_score