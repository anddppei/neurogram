# Model Complexity Comparison — 2026-12-25

## Run identity

- Repository: `anddppei/neurogram`
- Research run: `51721332646`
- Commit: `ea14f87ab9e1eef9bd5776a67e5cd35401613bdb`
- Instrument: OKX `GRAM-USDT-SWAP` (GRAMUSDT)
- Primary interval: `15m`
- Requested history: 190 days; actual primary-interval coverage: 189.979 days
- Paper-only: true
- Historical holdout: retired / not evaluated in this run
- Champion activated: false

All seven retained market-data CSV files (1m, 5m, 15m, 1H, 4H, 1D, 1W) were checked against the SHA-256 values in `run_manifest.json`; all hashes matched. The 1W series contains 175 days and is explicitly marked partial; the other series are marked complete by the manifest.

## Protocol

Pre-registered comparison on the 17 `base_15m` features only:

- `reference_gru_64`: hidden size 64, dropout 0.20, weight decay 0.01.
- `compact_gru_16`: hidden size 16, dropout 0.35, weight decay 0.05.
- Three chronological folds, identical fold boundaries and fixed threshold 0.60.
- Scalers fitted separately on each fold's training era.
- Same logistic baseline (`C=0.1`) in both variants.
- Fees/slippage included by the paper backtest.
- No fold-specific or variant-specific threshold optimization.
- `holdout_access: false`; no automatic winner selection or Champion promotion.

The reported aggregate below is the arithmetic sum of returns from three independent folds. It is not a single continuous portfolio return.

## Results

| Variant | Model | Trades | Fold 1 net | Fold 2 net | Fold 3 net | Sum of fold returns | Positive folds | Mean fold PF | Mean fold max DD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU-64 | GRU | 358 | -12.30% | -3.62% | -10.84% | -26.76% | 0/3 | 0.820 | 13.66% |
| GRU-16 | GRU | 243 | -13.16% | -0.19% | +6.28% | -7.08% | 1/3 | 0.946 | 8.37% |
| Shared baseline | Logistic | 362 | -16.23% | -2.91% | -4.13% | -23.27% | 0/3 | 0.848 | 14.47% |

The compact GRU improved the observed fold-return sum and average drawdown versus the reference GRU in this experiment, but it remained negative in aggregate and was positive in only one of three folds. Its mean fold profit factor remained below 1.0. This is promising as a complexity/regularization research signal, not evidence of a reliable trading edge.

The logistic baseline is identical across both GRU comparisons because it is intentionally the same control model.

## Candidate and safety gates

- Validation threshold selection: blocked. No tested threshold passed all configured profitability and risk gates.
- Validation paper simulation: zero trades, status `blocked_no_validation_threshold`.
- Candidate gate: `blocked_consumed_holdout`; prospective paper-forward evidence is required.
- Historical test/holdout: `not_evaluated_consumed`.
- `champion_activated: false`.
- Real orders remain disabled; this run is research/paper only.
- News feed status: unavailable/neutral; zero news events were incorporated.

## Decision

Do not promote either GRU to Champion and do not enable live execution. Keep GRU-16 as a research candidate for a prospective, strictly paper-only forward evaluation. Require a predeclared observation window and sufficient trade count, positive after-cost net return, profit factor above 1, controlled drawdown, and stability across market regimes before considering promotion. Do not tune against the retired historical holdout.

## Reproducibility

The authoritative raw outputs are the workflow artifact `neurogram-gramusdt-51721332646`, containing `experiment.json`, `run_manifest.json`, the seven market-data CSVs, and `model.pt`. The artifact's data hashes were independently verified after download.
