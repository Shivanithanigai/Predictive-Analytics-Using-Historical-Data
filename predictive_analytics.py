"""
Predictive Analytics Using Historical Data
============================================
Goal: Build a predictive model to forecast future trends from historical sales data.

Pipeline:
1. Load and clean historical dataset
2. Feature engineering (time-based features, lag features, rolling stats)
3. Train/test split (time-based)
4. Train regression models (Linear Regression & Random Forest)
5. Evaluate accuracy (MAE, RMSE, R^2, MAPE)
6. Visualize predictions vs actuals + forecast future trend
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. Load & clean data
# -----------------------------
df = pd.read_csv("/home/claude/predictive_analytics_project/data/historical_sales.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Handle missing values (if any) via interpolation
df["sales"] = df["sales"].interpolate(method="linear")

# Remove duplicates
df = df.drop_duplicates(subset="date").reset_index(drop=True)

print(f"Dataset shape after cleaning: {df.shape}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Missing values: {df['sales'].isna().sum()}")

# -----------------------------
# 2. Feature engineering
# -----------------------------
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear
df["time_index"] = np.arange(len(df))  # numeric trend feature

# Lag features
for lag in [1, 7, 14, 30]:
    df[f"lag_{lag}"] = df["sales"].shift(lag)

# Rolling mean features
df["rolling_mean_7"] = df["sales"].shift(1).rolling(window=7).mean()
df["rolling_mean_30"] = df["sales"].shift(1).rolling(window=30).mean()

# Drop rows with NaNs created by lag/rolling features
df_model = df.dropna().reset_index(drop=True)

feature_cols = [
    "time_index", "day_of_week", "month", "day_of_year",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_mean_30"
]
target_col = "sales"

# -----------------------------
# 3. Time-based train/test split (last 90 days = test)
# -----------------------------
test_size = 90
train_df = df_model.iloc[:-test_size]
test_df = df_model.iloc[-test_size:]

X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

print(f"\nTrain size: {len(train_df)}, Test size: {len(test_df)}")

# -----------------------------
# 4. Train models
# -----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    predictions[name] = preds

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE (%)": mape}

# -----------------------------
# 5. Print evaluation results
# -----------------------------
results_df = pd.DataFrame(results).T
print("\nModel Evaluation Metrics:")
print(results_df.round(3))

results_df.to_csv("/home/claude/predictive_analytics_project/outputs/model_evaluation_metrics.csv")

# Pick best model by RMSE
best_model_name = results_df["RMSE"].idxmin()
print(f"\nBest model: {best_model_name}")

# -----------------------------
# 6. Visualization: predictions vs actuals
# -----------------------------
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Full historical series with test predictions overlay
axes[0].plot(df_model["date"], df_model["sales"], label="Historical Sales", color="steelblue", alpha=0.6)
for name, preds in predictions.items():
    axes[0].plot(test_df["date"], preds, label=f"{name} Prediction", linewidth=2)
axes[0].set_title("Historical Sales with Model Predictions (Test Period)")
axes[0].set_xlabel("Date")
axes[0].set_ylabel("Sales")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Plot 2: Zoomed-in test period - actual vs predicted
axes[1].plot(test_df["date"], y_test.values, label="Actual", color="black", linewidth=2)
for name, preds in predictions.items():
    axes[1].plot(test_df["date"], preds, label=f"{name} Predicted", linestyle="--", linewidth=2)
axes[1].set_title("Test Period: Actual vs Predicted Sales (Last 90 Days)")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Sales")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/home/claude/predictive_analytics_project/outputs/predictions_vs_actuals.png", dpi=150)
plt.close()

# -----------------------------
# 7. Forecast future trend (next 60 days) using best model
# -----------------------------
best_model = models[best_model_name]

# Refit best model on ALL available data for forecasting
best_model.fit(df_model[feature_cols], df_model[target_col])

future_days = 60
last_date = df["date"].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_days, freq="D")

# Iteratively forecast (since lag features depend on previous predictions)
history = df[["date", "sales"]].copy()
forecasts = []

for date in future_dates:
    time_index = len(history)
    day_of_week = date.dayofweek
    month = date.month
    day_of_year = date.dayofyear

    lag_1 = history["sales"].iloc[-1]
    lag_7 = history["sales"].iloc[-7]
    lag_14 = history["sales"].iloc[-14]
    lag_30 = history["sales"].iloc[-30]
    rolling_mean_7 = history["sales"].iloc[-7:].mean()
    rolling_mean_30 = history["sales"].iloc[-30:].mean()

    features = pd.DataFrame([{
        "time_index": time_index,
        "day_of_week": day_of_week,
        "month": month,
        "day_of_year": day_of_year,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "lag_14": lag_14,
        "lag_30": lag_30,
        "rolling_mean_7": rolling_mean_7,
        "rolling_mean_30": rolling_mean_30
    }])

    pred = best_model.predict(features)[0]
    forecasts.append(pred)

    history = pd.concat([history, pd.DataFrame({"date": [date], "sales": [pred]})], ignore_index=True)

forecast_df = pd.DataFrame({"date": future_dates, "forecasted_sales": np.round(forecasts, 2)})
forecast_df.to_csv("/home/claude/predictive_analytics_project/outputs/future_forecast.csv", index=False)

# -----------------------------
# 8. Visualize forecast
# -----------------------------
plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["sales"], label="Historical Sales", color="steelblue", alpha=0.6)
plt.plot(forecast_df["date"], forecast_df["forecasted_sales"],
         label=f"Forecast ({best_model_name})", color="darkorange", linewidth=2)
plt.axvline(x=last_date, color="gray", linestyle="--", alpha=0.7, label="Forecast Start")
plt.title(f"Sales Forecast - Next {future_days} Days")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/predictive_analytics_project/outputs/future_forecast.png", dpi=150)
plt.close()

print("\nForecast generated for next 60 days. Sample:")
print(forecast_df.head())
print("\nAll outputs saved to /home/claude/predictive_analytics_project/outputs/")
