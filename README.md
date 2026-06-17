# Predictive Analytics Using Historical Data

Build a predictive model to forecast future trends from historical sales data.

## Project Structure
```
predictive_analytics_project/
├── data/
│   ├── generate_data.py        # Generates synthetic historical sales data
│   └── historical_sales.csv    # 3 years of daily sales data (2023-2025)
├── predictive_analytics.py     # Main pipeline: preprocessing, modeling, forecasting
└── outputs/
    ├── model_evaluation_metrics.csv   # MAE, RMSE, R², MAPE for each model
    ├── predictions_vs_actuals.png     # Model predictions vs actual values
    ├── future_forecast.csv            # 60-day forward forecast
    └── future_forecast.png            # Forecast visualization
```

## Key Features Implemented
- **Regression & time-series style models**: Linear Regression and Random Forest, using
  lag features (1, 7, 14, 30 days), rolling means, and calendar features (day of week,
  month, day of year, time index) to capture trend and seasonality.
- **Data cleaning/preprocessing**: missing value interpolation, deduplication, sorting,
  and feature engineering pipeline.
- **Model evaluation**: MAE, RMSE, R², and MAPE computed on a held-out 90-day test period
  (time-based split, no data leakage).
- **Visualization**: actual vs predicted plots and a 60-day forward forecast chart.

## Results (this run)
| Model              | MAE   | RMSE  | R²    | MAPE (%) |
|--------------------|-------|-------|-------|----------|
| Linear Regression  | 8.85  | 11.07 | 0.78  | 2.72     |
| Random Forest      | 11.65 | 13.93 | 0.65  | 3.51     |

Linear Regression performed best (lowest RMSE) and was used to generate the 60-day forecast.

## How to Run
```bash
python3 data/generate_data.py        # (optional) regenerate the dataset
python3 predictive_analytics.py      # run full pipeline: train, evaluate, forecast, plot
```

## Notes
- Replace `data/historical_sales.csv` with your own dataset (columns: `date`, `sales`)
  to apply this pipeline to real data — no other code changes needed as long as the
  column names match.
- To predict further out, increase `future_days` in `predictive_analytics.py`.
