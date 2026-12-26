# GRAMUSDT 15m OHLCV + OI research dataset

The Telegram Mini App's **Проверить и выгрузить датасет OI** action calls the
`getOpenInterestResearchDataset` Serverless endpoint. The endpoint reads only
the project's stored GRAMUSDT 15m candles and GRAM-USDT-SWAP OI samples.

## Alignment and quality rules

- Join OI observations to candles only when the OI timestamp exactly equals
  the candle `open_time`.
- Never forward-fill, interpolate, or silently shift OI timestamps.
- If OI timestamps instead match candle close times, the endpoint reports
  `oi_matches_candle_close_time_review_required` and withholds the CSV.
- If OKX revised an observation, keep the latest retrieved revision for that
  timestamp; the revision count remains visible in diagnostics.
- The CSV is withheld until there is one contiguous run of at least 3,000
  aligned 15-minute rows. A total of 3,000 scattered rows is not sufficient.
- Export is capped at the latest 6,000 rows of the longest contiguous run.
- The export contains only the nine columns required by the offline volatility
  study. It does not expose raw payloads or data for other instruments.

The endpoint returns diagnostics by default. It includes the CSV only when the
Telegram Mini App explicitly requests `includeCsv: true`. The Mini App's
Serverless call requires Telegram context; a direct browser URL does not expose
the stored dataset.

## Next research step

Download `gramusdt_15m_with_oi.csv` from the Mini App once the endpoint reports
that the contiguous-row threshold is met. Run:

```bash
neurogram open-interest-volatility-study --data data/gramusdt_15m_with_oi.csv
```

The study keeps its final 30% holdout untouched and compares price-only,
price+HAR, HAR+OI without USD, and HAR+OI with USD. Positive exploratory results
do not promote a model or enable forecasts/orders.