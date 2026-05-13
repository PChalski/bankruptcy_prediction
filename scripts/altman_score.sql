CREATE VIEW altman_score AS
WITH base AS (
SELECT 
    "Current Assets/Total Assets" AS assets_ratio,
    "Current Liability to Assets" AS liability_to_assets,
    "Retained Earnings to Total Assets" AS retained_earning_to_assets,
    "ROA(C) before interest and depreciation before interest" AS ebit_to_assets,
    "Equity to Liability" AS equity_to_liabilities,
    "Total Asset Turnover" AS asset_turnover,
    "Bankrupt?" AS bankrupt
FROM finances
)
SELECT
    assets_ratio,
    liability_to_assets,
    retained_earning_to_assets,
    ebit_to_assets, 
    equity_to_liabilities,
    asset_turnover,
    bankrupt,
    --- X1 = working capital to total assets
    (assets_ratio - liability_to_assets) AS X1, 
    --- X2 = retained earnings to total assets
    retained_earning_to_assets AS X2,
    --- X3 = EBIT to total assets
    ebit_to_assets AS X3,
    --- X4 = equity to liabilities
    equity_to_liabilities AS X4,
    --- X5 = total asset turnover
    asset_turnover AS X5,
    --- Altman Z-score
    1.2 * (assets_ratio - liability_to_assets) +
    1.4 * retained_earning_to_assets +
    3.3 * ebit_to_assets +
    0.6 * equity_to_liabilities + 
    1.0 * asset_turnover AS z_score,
    --- Benchmark predictions
    CASE WHEN 
        1.2 * (assets_ratio - liability_to_assets) +
        1.4 * retained_earning_to_assets +
        3.3 * ebit_to_assets +
        0.6 * equity_to_liabilities + 
        1.0 * asset_turnover < 1.81
    THEN 1 ELSE 0 END AS altman_pred
FROM base;