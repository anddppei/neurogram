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

## Local real-candle parity check

A recent 85-candle contiguous OHLCV window was taken from the run's OKX `GRAM-USDT-SWAP` 15m history. The same causal 17-feature definitions were calculated from that window in Python, the exported candidate scaler was applied, and the resulting 64 × 17 float32 sequence was evaluated by PyTorch and a JavaScript implementation of the repository's reset/update/new GRU equations and output head.

PyTorch reference:
- Logits: `[0.07516448199748993, 0.044353798031806946]`
- Raw P(up): `0.4922979474067688`
- Class-weight-corrected P(up): `0.4796854972099345`

JavaScript result:
- Logits: `[0.075164509533815, 0.044353801079114]`
- Raw P(up): `0.492297918988`
- Class-weight-corrected P(up): `0.479685468741`

Maximum absolute differences:
- Logits: approximately `2.8e-8`.
- Raw P(up): approximately `2.9e-8`.
- Corrected P(up): approximately `2.9e-8`.

All are below the local comparison tolerance of `1e-5`.

## Scope and limitations

This is a local cross-runtime check for the new candidate using a real-candle-derived standardized feature sequence. The JavaScript GRU equations were checked against the repository kernel source, while the feature builder has its separate existing CI tests for real-candle feature parity and the complete 64 × 17 feature window.

This result is **not yet a dedicated CI fixture for this exact newly exported candidate**, and it does not authorize forecast creation, Champion promotion, or paper execution. The next engineering gate is to add the new artifact's real-candle end-to-end fixture to CI and verify the exact deployed inference path.

## Safety decision

- Forecast creation remains disabled.
- Real orders remain disabled.
- Champion remains inactive.
- The retired historical holdout remains closed and must not be used for tuning.
- Do not interpret one local parity window as evidence of predictive edge.

Prospective observational collection may be considered only after the exact candidate and inference path pass the CI parity gate. Any such collection remains GRAMUSDT 15m research-only and must not submit exchange orders.
