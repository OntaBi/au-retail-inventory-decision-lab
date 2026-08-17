# Feature Engineering

Target: 7-day forward SKU × Site unit demand.

Features:
- lag 1 / 7 / 14 / 28
- rolling 7 / 28 / 56-day demand
- rolling volatility
- recent non-zero rate
- discount / price signals
- weekday / month
- AU retail-event code
- category / subcategory
- site / state / tier / climate
- RRP

All lag and rolling features are leakage-safe and use information available at or before the forecast origin.
