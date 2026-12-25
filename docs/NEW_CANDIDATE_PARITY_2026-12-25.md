# Newly trained compact GRU-16 inference parity — 2026-12-25

## Candidate identity

- Research workflow: [51751730153](https://github.com/anddppei/neurogram/actions/runs/51751730153)
- Research run: `gramusdt-15m-okx-20261225T080349Z`
- Candidate artifact SHA-256: `e3df98d109178508a9908a99916f6e648c63140047b7917c7866fffa48f5985e`
- Symbol/interval: `GRAMUSDT` / `15m`
- Architecture: PyTorch `torch.nn.GRU`, hidden size 16, 17 ordered base_15m features, sequence length 64.
- Forecast horizon: 4 bars.
- Observation threshold: 0.60; `threshold_is_validated=false`.
- Activation state: `candidate_export_only_parity_not_yet_verified`.

## Local real-candle parity checks

### Recent 85-candle window

A recent 85-candle contiguous OHLCV window was taken from the run's OKX `GRAM-USDT-SWAP` 15m history. The same causal 17-feature definitions were calculated from that window in Python, the exported candidate scaler was applied, and the resulting 64 × 17 float32 sequence was evaluated by PyTorch and a JavaScript implementation of the repository's reset/update/new GRU equations and output head.

| Measurement | PyTorch | JavaScript |
|---|---:|---:|
| Logit 0 | 0.0751644820 | 0.0751644523 |
| Logit 1 | 0.0443537980 | 0.0443537974 |
| Raw P(up) | 0.4922979474 | 0.4922979455 |
| Corrected P(up) | 0.4796854972 | 0.4796854954 |

Maximum absolute difference: logits `2.97e-8`, raw probability `1.87e-9`, corrected probability `1.86e-9`.

### Four market regimes

Four additional 64 × 17 sequences were built from the full historical 15m data and evaluated by both runtimes. The windows are descriptive parity cases, not a performance sample.

| Regime / window end (UTC) | 64-bar market return | 64-bar volatility | PyTorch corrected P(up) | Max logit difference |
|---|---:|---:|---:|---:|
| Rising — 2026-12-05 17:45 | +13.62% | 1.129% | 45.70% | 6.13e-8 |
| Falling — 2026-12-04 23:00 | -20.53% | 1.407% | 60.60% | 5.52e-8 |
| Sideways — 2026-08-02 00:00 | 0.00% | 0.128% | 45.86% | 4.94e-8 |
| High volatility — 2026-12-05 14:00 | -6.30% | 1.679% | 43.91% | 6.15e-8 |

Across all four windows, maximum absolute raw/corrected probability differences were below `5.1e-8`. All local comparisons are well inside the `1e-5` tolerance.

## Scope and limitations

These are local cross-runtime checks for the new candidate using real-candle-derived standardized feature sequences. Python generated the causal feature rows and applied the exported scaler; JavaScript evaluated the resulting sequences using the GRU equations matching the repository kernel. The feature builder has separate existing CI tests for real-candle feature parity and the complete 64 × 17 feature window.

This is **not yet a dedicated CI fixture for this exact newly exported candidate**, nor a CI test of the complete deployed candle-to-probability path. It does not authorize forecast creation, Champion promotion, or paper execution. The next engineering gate is to add this exact candidate's real-candle fixture to CI and verify the deployed inference path.

The regime probabilities also show why parity must not be confused with predictive quality: the model's output does not consistently follow the observed market direction across these four selected windows. No inversion, threshold adjustment, or model tuning is justified by these examples.

## Safety decision

- Forecast creation remains disabled.
- Real orders remain disabled.
- Champion remains inactive.
- The retired historical holdout remains closed and must not be used for tuning.
- Do not interpret one local parity check or four selected windows as evidence of predictive edge.

Prospective observational collection may be considered only after the exact candidate and inference path pass the CI parity gate. Any such collection remains GRAMUSDT 15m research-only and must not submit exchange orders.
