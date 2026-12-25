# Compact GRU-16 candidate review — 2026-12-25

## Artifact and data integrity

- Research workflow: `51731930228` (completed successfully).
- Artifact: `neurogram-gramusdt-51731930228` (4,814,004 bytes; SHA-256 `dca1113d7c00a254572bc5f1014bfea85569392e026b21c1eaf3c46f92cd176e`).
- Candidate file SHA-256: `87cad137422db00783971ab9bb5fdb9df80a2ca0113a0bdfd895572ae2e8c067`.
- Instrument: OKX `GRAM-USDT-SWAP`; model scope: `GRAMUSDT`, 15m.
- 15m history: 18,239 candles, 189.979 days of the requested 190 days (coverage 99.99%).
- 1m, 5m, 15m, 1H, 4H, and 1D data were marked complete. 1W is partial (175 days / 92.11%); it is not used by this base_15m candidate.
- Candidate source fingerprint is restricted to pre-holdout feature rows and eligible labels. Training cutoff: 2026-12-04 14:00 UTC; 7,679 training targets; fixed 3-epoch refit; 64-bar input sequence; 17 base_15m features.
- Historical holdout was not used for refit and remains retired/consumed. It was not re-evaluated.

## Model evidence

### Validation (threshold selection only)

At the validation-selected threshold 0.70: 45 paper trades, 66.67% win rate, +5.52% net return, profit factor 1.394, and 5.85% maximum drawdown. Classification accuracy was 53.94%, precision 49.81%, recall 35.46%, and F1 41.42%.

This is a validation result, not a prospective result. It must not be presented as a proven live edge. The exported candidate deliberately records `threshold_is_validated=false` and uses an observation threshold of 0.60; its forecast-creation and real-order flags are both false.

### Compact GRU-16 walk-forward diagnostics

Fixed threshold 0.60, three chronological folds, no fold-level threshold optimization:

| Fold | Trades | Net return | Profit factor | Max drawdown |
|---|---:|---:|---:|---:|
| 1 | 86 | -13.39% | 0.585 | 15.02% |
| 2 | 68 | -0.88% | 0.942 | 4.48% |
| 3 | 80 | +6.28% | 1.230 | 6.42% |

Only one of three folds was positive. The first fold breached the 15% drawdown limit marginally. This is not stable evidence of an edge. A single positive validation aggregate does not override the fold instability.

The historical candidate gate remains `blocked_consumed_holdout`: the old holdout has already been reviewed and cannot authorize promotion. The required next evidence is prospective paper-forward.

## Actual exported tensor parity check

The exact exported `compact_gru16_candidate.json` tensors were loaded into both the JavaScript GRU equation implementation and PyTorch's `torch.nn.GRU(batch_first=True)` plus the exported linear head. A deterministic 64-step × 17-feature normalized input sequence was evaluated by both.

- Maximum absolute hidden-state difference: approximately `3.99e-8`.
- Maximum absolute logit difference: approximately `3.81e-8`.

This is well inside the planned `1e-5` tolerance and verifies the actual exported tensor layout/gate math for the tested sequence. It is not yet a full candle-to-probability end-to-end parity test: additional actual-candle feature windows, probability correction, warm-up, and edge-case fixtures remain required.

## Decision

- Candidate export: complete.
- Actual tensor forward-pass parity: passed for the deterministic test sequence.
- Full feature + candidate inference parity: incomplete.
- Forecast creation: disabled.
- Champion: not activated.
- Real orders: disabled.
- Next gate: reproducible end-to-end parity fixtures followed by a separately monitored prospective paper-forward period. Do not tune against or reopen the retired holdout.
