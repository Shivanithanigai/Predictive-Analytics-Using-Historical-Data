"""
Generates a synthetic historical sales dataset with trend, seasonality, and noise.
"""
import pandas as pd
import numpy as np

np.random.seed(42)

# 3 years of daily data
dates = pd.date_range(start="2023-01-01", end="2025-12-31", freq="D")
n = len(dates)

t = np.arange(n)

# Components
trend = 200 + 0.15 * t                                  # gradual upward trend
yearly_seasonality = 50 * np.sin(2 * np.pi * t / 365.25)  # yearly cycle
weekly_seasonality = 15 * np.sin(2 * np.pi * t / 7)       # weekly cycle
noise = np.random.normal(0, 10, n)

sales = trend + yearly_seasonality + weekly_seasonality + noise
sales = np.maximum(sales, 0)  # no negative sales

df = pd.DataFrame({
    "date": dates,
    "sales": np.round(sales, 2)
})

df.to_csv("/home/claude/predictive_analytics_project/data/historical_sales.csv", index=False)
print(df.head())
print(f"\nGenerated {len(df)} rows")
