# Executive Summary — HHS Capacity & Care Load Analytics

## Dataset
The supplied CSV contains **720 valid reporting observations** from **2023-01-12 to 2025-12-21**. The raw file contains 450 blank trailing rows, which were excluded.

## Key findings
- Historical peak combined CBP + HHS load: **11,762** on **2023-12-20**.
- Latest combined load: **2,502** on **2025-12-21**.
- Historical 90th-percentile pressure threshold: **9,921 children**.
- Average combined load by year: 2023 = **8,847**, 2024 = **7,320**, 2025 = **2,576**.

## Forecast
Holt damped-trend exponential smoothing was tested on a 30-day holdout:
- MAE: **31.5**
- RMSE: **41.1**
- MAPE: **1.27%**

## Recommendations
1. Use 7- and 14-period rolling load measures to identify sustained pressure rather than isolated spikes.
2. Monitor intake versus discharge balance for early warning of accumulation.
3. Prioritize planning when load exceeds the historical 90th percentile for sustained periods.
4. Refresh forecasts whenever new reporting data arrives.
5. Treat percentile-based pressure as an analytical proxy; incorporate official capacity limits if they become available.
