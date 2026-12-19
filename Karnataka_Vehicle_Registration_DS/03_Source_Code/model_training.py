"""Reusable time-series feature builder and forecasting model training utilities."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


def build_monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate registrations to monthly totals and construct trend/seasonal features."""
    ts = df.groupby("date")["registrations"].sum().reset_index().sort_values("date").reset_index(drop=True)
    ts["t"] = np.arange(len(ts))
    ts["month_num"] = ts["date"].dt.month
    ts["is_covid"] = ts["date"].between("2020-03-01", "2021-06-30").astype(int)
    ts["is_festive"] = ts["month_num"].isin([10, 11]).astype(int)
    ts["lag_1"] = ts["registrations"].shift(1)
    ts["lag_12"] = ts["registrations"].shift(12)
    ts["rolling_3"] = ts["registrations"].rolling(3).mean()
    return ts


def build_design_matrix(ts: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the trend + seasonal dummy feature matrix X and target y."""
    X = pd.get_dummies(ts[["t", "month_num"]], columns=["month_num"], drop_first=True)
    y = ts["registrations"]
    return X, y


def evaluate_regression_models(ts: pd.DataFrame, split_ratio: float = 0.85) -> tuple[pd.DataFrame, dict]:
    """Train and evaluate LinearRegression, Ridge, and RandomForestRegressor on non-COVID train split."""
    X, y = build_design_matrix(ts)
    mask = ~ts["date"].between("2020-03-01", "2021-06-30")
    split = int(len(ts) * split_ratio)
    train_idx = mask & (ts.index < split)
    test_idx = ts.index >= split

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=1.0)": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    rows = []
    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X[train_idx], y[train_idx])
        pred = mdl.predict(X[test_idx])
        mape = float(np.mean(np.abs((y[test_idx] - pred) / y[test_idx])) * 100)
        rows.append({
            "Model": name,
            "R2_Score": round(float(r2_score(y[test_idx], pred)), 4),
            "MAE": round(float(mean_absolute_error(y[test_idx], pred)), 2),
            "RMSE": round(float(root_mean_squared_error(y[test_idx], pred)), 2),
            "MAPE_Pct": round(mape, 2),
        })
        fitted[name] = (mdl, pred)

    metrics_df = pd.DataFrame(rows).sort_values("R2_Score", ascending=False).reset_index(drop=True)
    return metrics_df, {"X": X, "y": y, "train": train_idx, "test": test_idx, "fitted": fitted}
