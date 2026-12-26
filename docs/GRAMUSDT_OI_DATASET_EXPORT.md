# GRAMUSDT 15m OHLCV + OI research dataset

The Telegram Mini App's **Проверить и выгрузить датасет OI** action calls the
`getOpenInterestResearchDataset` Serverless endpoint. The endpoint reads only
the project's stored GRAMUSDT 15m candles and GRAM-USDT-SWAP OI samples.

## Causal availability and quality rules

- `observedAt` is the exchange observation timestamp; `retrievedAt` is when
  the research system actually persisted the finalized observation.
- A sample is assigned only to the first candle whose close time is at or
  after `retrievedAt`. It can never be attached to a candle that had already
  closed before the sample was available.
- Each OI sample is used at most once. Missing intervals are never forward-
  filled or interpolated.
- Samples older than 30 minutes at the assigned candle close are withheld.
- If OKX revised an observation, keep the latest retrieved revision for that
  observation timestamp; the revision count remains visible in diagnostics.
- The CSV is withheld until one contiguous run of at least 3,000
  causally-aligned 15-minute rows exists. A total of 3,000 scattered rows is
  not sufficient.
- Export is capped at the latest 6,000 rows of the longest contiguous run.
- The CSV includes both OI observation and retrieval timestamps so availability
  can be audited independently.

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
