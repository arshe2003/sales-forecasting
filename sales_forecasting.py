"""Monthly sales forecasting for the Sample Superstore dataset.

Loads the order-level data, aggregates it to monthly revenue, shows the
seasonal pattern, and forecasts the next 12 months with Holt-Winters
exponential smoothing. A seasonal naive forecast is kept as a baseline,
and both models are scored on the last 12 months of data.

Run from this folder:  python3 sales_forecasting.py
Outputs: data/monthly_revenue.csv, forecast.csv, charts/*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "Sample - Superstore.csv"
MONTHLY_FILE = BASE / "data" / "monthly_revenue.csv"
FORECAST_FILE = BASE / "forecast.csv"
CHARTS = BASE / "charts"

GREEN = "#14532D"
GREY = "#6B7280"
ORANGE = "#C2410C"


def load_monthly():
    """Read the order data and aggregate it to one row per month."""
    orders = pd.read_csv(DATA_FILE, parse_dates=["Order Date"])
    orders["month"] = orders["Order Date"].dt.to_period("M").dt.to_timestamp()
    monthly = orders.groupby("month").agg(
        revenue=("Sales", "sum"), orders=("Order ID", "nunique")
    )
    monthly = monthly.asfreq("MS")
    monthly.index.freq = "MS"
    return monthly


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs((actual - np.asarray(predicted)) / actual)) * 100)


def plot_history(monthly):
    """Monthly revenue over the full period, with a 12-month rolling average."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly.index, monthly["revenue"], color=GREEN, label="Monthly revenue")
    ax.plot(
        monthly.index,
        monthly["revenue"].rolling(12).mean(),
        color=ORANGE,
        linestyle="--",
        label="12-month average",
    )
    ax.set_title("Monthly revenue, Jan 2014 – Dec 2017")
    ax.set_ylabel("Revenue ($)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "monthly_revenue.png", dpi=150)
    plt.close(fig)


def plot_seasonal(monthly):
    """Average revenue for each calendar month, across all four years."""
    by_month = monthly.groupby(monthly.index.month)["revenue"].mean()
    by_month.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(by_month.index, by_month.values, color=GREEN)
    ax.axhline(monthly["revenue"].mean(), color=ORANGE, linestyle="--",
               label="Overall monthly average")
    for i, value in enumerate(by_month.values):
        ax.text(i, value + 2000, f"${value:,.0f}", ha="center", fontsize=8)
    ax.set_title("Average revenue by calendar month (2014–2017)")
    ax.set_ylabel("Average monthly revenue ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "seasonal_pattern.png", dpi=150)
    plt.close(fig)


def plot_decomposition(monthly):
    """Trend, seasonal and residual components of monthly revenue."""
    result = seasonal_decompose(monthly["revenue"], model="additive", period=12)
    fig = result.plot()
    fig.set_size_inches(10, 7)
    fig.axes[0].set_title("")
    fig.suptitle("Decomposition of monthly revenue", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(CHARTS / "decomposition.png", dpi=150)
    plt.close(fig)


def plot_holdout(monthly, test, hw_forecast, naive_forecast):
    """Actual revenue against both forecasts over the 12-month holdout."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly.index, monthly["revenue"], color=GREY,
            label="Actual revenue")
    ax.plot(test.index, hw_forecast, color=GREEN, marker="o",
            label="Holt-Winters forecast")
    ax.plot(test.index, naive_forecast, color=ORANGE, marker="o",
            linestyle="--", label="Seasonal naive forecast")
    ax.axvline(test.index[0], color=GREY, linestyle=":", alpha=0.7)
    ax.set_title("Holdout: actual revenue vs forecasts, 2017")
    ax.set_ylabel("Revenue ($)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "forecast_holdout.png", dpi=150)
    plt.close(fig)


def main():
    monthly = load_monthly()
    monthly.to_csv(MONTHLY_FILE, index_label="month")
    print(f"{len(monthly)} months, {monthly.index[0].date()} to "
          f"{monthly.index[-1].date()}")
    print(f"Total revenue: ${monthly['revenue'].sum():,.2f}, "
          f"total orders: {int(monthly['orders'].sum()):,}")
    print(f"Average monthly revenue: ${monthly['revenue'].mean():,.2f}")

    # Seasonal pattern: average revenue by calendar month.
    by_month = monthly.groupby(monthly.index.month)["revenue"].mean()
    best = by_month.idxmax()
    worst = by_month.idxmin()
    print(f"Strongest month: {best} (${by_month[best]:,.0f} on average), "
          f"weakest: {worst} (${by_month[worst]:,.0f} on average), "
          f"ratio {by_month[best] / by_month[worst]:.1f}x")

    plot_history(monthly)
    plot_seasonal(monthly)
    plot_decomposition(monthly)

    # Hold out the last 12 months and score both models on them.
    train, test = monthly.iloc[:-12], monthly.iloc[-12:]
    hw_fit = ExponentialSmoothing(
        train["revenue"], trend="add", seasonal="add",
        seasonal_periods=12,
    ).fit()
    hw_forecast = hw_fit.forecast(12)
    # Seasonal naive: this year's month = last year's same month.
    naive_forecast = train["revenue"].iloc[-12:].values
    print(f"\nHoldout (2017) Holt-Winters: RMSE ${rmse(test['revenue'], hw_forecast):,.0f}, "
          f"MAPE {mape(test['revenue'], hw_forecast):.1f}%")
    print(f"Holdout (2017) seasonal naive: RMSE ${rmse(test['revenue'], naive_forecast):,.0f}, "
          f"MAPE {mape(test['revenue'], naive_forecast):.1f}%")
    plot_holdout(monthly, test, hw_forecast, naive_forecast)

    # Refit on all 48 months and forecast the next 12.
    full_fit = ExponentialSmoothing(
        monthly["revenue"], trend="add", seasonal="add",
        seasonal_periods=12,
    ).fit()
    forecast = full_fit.forecast(12)
    simulations = full_fit.simulate(
        12, repetitions=1000, rng=np.random.default_rng(42)
    )
    future = pd.DataFrame({
        "month": forecast.index,
        "forecast": forecast.values.round(0),
        "lower_95": simulations.quantile(0.025, axis=1).values.round(0),
        "upper_95": simulations.quantile(0.975, axis=1).values.round(0),
    })
    future.to_csv(FORECAST_FILE, index=False)
    print(f"\n12-month forecast total: ${future['forecast'].sum():,.0f} "
          f"(2017 actual: ${monthly.loc['2017']['revenue'].sum():,.0f})")
    print(future.to_string(index=False))
    print(f"\nWrote {MONTHLY_FILE.name}, {FORECAST_FILE.name} and 4 charts.")


if __name__ == "__main__":
    main()
