# Unified Fusion Engine

NEUROGRAM combines three auditable research sources for GRAMUSDT on closed 15-minute candles:

1. Technical: EMA gaps, momentum, RSI, ATR and volume-derived features.
2. Mathematical: rolling realized volatility, return z-score, efficiency ratio, range position, volume z-score and volatility-adjusted momentum.
3. News: reliability-weighted event features with publication-time gating and 1h/4h/24h trailing windows.

## Fusion contract

`build_fusion_features(candles, news_events=())` returns the joined feature matrix and component scores. The initial transparent score uses technical 40%, mathematical 35%, and news 25%. When there is no event in the trailing 24 hours, the news weight is removed and the remaining weights are renormalized; missing news is not interpreted as negative or positive news.

`classify_fusion_signal` is a conservative research helper. It emits LONG or SHORT only when both score magnitude and agreement-adjusted confidence pass thresholds; otherwise it emits WAIT. This is not a calibrated probability and is not an order instruction.

The training entry point consumes fusion features. It accepts optional normalized news records through `news_events`; absent records produce neutral news features. No automated news collector or persistent news store is included yet, so the standard research workflow currently trains without live news events.

## Anti-leakage and safety

All rolling features are trailing and causal. News becomes available only after its actual timezone-aware publication timestamp. Event studies use forward returns only after publication and are descriptive, not causal proof. Training retains chronological purged splits and an untouched independent test; no holdout tuning is permitted. Paper-only remains enforced and champion activation remains disabled. No order execution is implemented.
