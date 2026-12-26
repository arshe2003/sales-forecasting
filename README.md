# Sales Forecasting — Sample Superstore

Monthly revenue forecasting for a US retail store, using four years of order
data. The seasonal pattern is measured first, then a Holt–Winters model
forecasts the next 12 months and is scored against a seasonal naive baseline
on a one-year holdout.

## Data

Tableau's Sample – Superstore dataset: 9,994 order lines, 5,009 orders,
January 2014 – December 2017, total revenue $2,297,200.86. The raw file is
in `data/Sample - Superstore.csv` (public mirror:
https://huggingface.co/datasets/An-j96/SuperstoreData).

The order data is aggregated to one row per month: `data/monthly_revenue.csv`
(48 months, monthly revenue and order count).

## Method

- **Monthly series:** revenue summed per month, January 2014 – December 2017.
- **Seasonality:** average revenue by calendar month, and an additive
  decomposition (trend + seasonal + residual) with a 12-month period.
- **Forecast model:** Holt–Winters exponential smoothing, additive trend and
  additive seasonality, seasonal period 12.
- **Baseline:** seasonal naive — each month of the forecast year is set equal
  to the same month a year earlier.
- **Testing:** the last 12 months (2017) are held out. Both models are trained
  on 2014–2016 and scored on 2017. The final model is then refit on all 48
  months and forecast 12 months ahead, with 95% prediction intervals from
  1,000 simulations of the fitted model.

## Findings

**Seasonality is strong and stable.** November averages $88,115 a month,
February $14,938 — a 5.9x gap between the best and worst month. September
($76,912) and December ($81,323) are the other peaks; January and February
are the trough every year. November and December together were 27.6% of
2017 revenue.

**The trend is up.** Annual revenue grew from $484,247 in 2014 to $733,215
in 2017 (+51.4%), with 2017 up 20.4% on 2016. Average monthly revenue over
the four years is $47,858.

**Holt–Winters beats the baseline.** On the 2017 holdout:

| Model | RMSE | MAPE |
|---|---|---|
| Holt–Winters | $13,983 | 17.6% |
| Seasonal naive | $18,986 | 24.5% |

The holdout year was stronger than the 2014–2016 trend, so both models
under-forecast 2017 — Holt–Winters by less. The largest miss is November
2017 ($118,448 actual vs $89,440 forecast), a month that was unusually
strong even by November standards.

## Forecast for 2018

Holt–Winters, refit on all 48 months. Total forecast revenue: **$914,921**,
+24.8% on 2017 actual revenue. The intervals are wide — monthly revenue is
volatile — so treat the point forecast as the central case, not a precise
figure.

| Month | Forecast | 95% interval |
|---|---|---|
| Jan 2018 | $49,689 | $27,520 – $70,589 |
| Feb 2018 | $41,840 | $17,248 – $62,777 |
| Mar 2018 | $74,872 | $50,131 – $100,407 |
| Apr 2018 | $61,538 | $35,370 – $88,942 |
| May 2018 | $68,508 | $36,337 – $100,956 |
| Jun 2018 | $65,393 | $30,343 – $103,881 |
| Jul 2018 | $67,086 | $26,018 – $112,571 |
| Aug 2018 | $66,667 | $14,607 – $116,185 |
| Sep 2018 | $108,143 | $51,824 – $163,135 |
| Oct 2018 | $77,815 | $14,838 – $143,338 |
| Nov 2018 | $115,965 | $46,037 – $187,708 |
| Dec 2018 | $117,405 | $36,002 – $195,831 |

The full forecast is in `forecast.csv`.

## Charts

![Monthly revenue](charts/monthly_revenue.png)

![Average revenue by calendar month](charts/seasonal_pattern.png)

![Decomposition of monthly revenue](charts/decomposition.png)

![Holdout: actual vs forecasts, 2017](charts/forecast_holdout.png)

## How to run

```bash
pip install -r requirements.txt
python3 sales_forecasting.py
```

The script regenerates `data/monthly_revenue.csv`, `forecast.csv` and the
four charts in `charts/`.

## Files

```
sales-forecasting/
├── sales_forecasting.py     # the full analysis, end to end
├── README.md
├── requirements.txt
├── forecast.csv             # 12-month Holt–Winters forecast with intervals
├── data/
│   ├── Sample - Superstore.csv   # raw order data
│   └── monthly_revenue.csv       # monthly revenue and order count
└── charts/
    ├── monthly_revenue.png
    ├── seasonal_pattern.png
    ├── decomposition.png
    └── forecast_holdout.png
```

## Limitations

- 48 months is a short series: the seasonal pattern rests on four
  observations per calendar month.
- The forecast extends the 2014–2017 upward trend. If growth slows, the
  2018 total will come in below $914,921 — the wide prediction intervals
  reflect that uncertainty.
- The model uses revenue only. It does not split the forecast by product
  category or region, and it does not account for promotions or price changes.
