# GRAMUSDT 15m GRU inference parity gate

## Current state

The tgcloud/lib/gru.js module contains an isolated, dependency-free forward-pass kernel for a single-layer, unidirectional torch.nn.GRU(batch_first=True) followed by the existing two-class linear head. Its gate order and reset-after candidate calculation match PyTorch's GRU equations.

The kernel is not imported by the scheduled task, status endpoint, Mini App, or forecast writer. It cannot create forecasts. The current research artifact's model.pt remains the legacy full-context model and must not be loaded as the compact candidate.

The research pipeline now writes a separate `compact_gru16_candidate.json` after at least two compact-GRU walk-forward folds complete. It uses the median fold best-epoch count, refits on base_15m labels ending before the retired holdout, and fits its scaler only on pre-holdout feature rows. The export records the source data hash, feature order, class weights, scaler, model tensors, cutoff, and safety flags. It is an offline research artifact only.

A JavaScript `tgcloud/lib/features.js` implementation now builds the ordered base_15m technical and mathematical features, and `tgcloud/lib/candidate.js` provides a research-only inference wrapper with inverse-class-weight probability correction. Neither module is connected to scheduled collection, forecast storage, or the Mini App. Feature parity against Python has not yet been established.

## Tensor export contract

For the selected compact GRU-16 candidate, an exporter must serialize:

- hiddenSize: 16.
- weight_ih_l0: row-major [3H, I].
- weight_hh_l0: row-major [3H, H].
- bias_ih_l0 and bias_hh_l0: [3H].
- head_weight: row-major [2, H].
- head_bias: [2].
- Ordered feature_names, fold-independent final scaler mean/scale, sequence length, horizon, fixed observation threshold, training data cutoff, source data hash, code SHA, and model artifact hash.

PyTorch GRU gate order is reset, update, new. The new gate uses tanh(W_in x + b_in + r * (W_hn h + b_hn)), not a reset-before-matrix-multiply approximation. The kernel uses stable sigmoid and softmax calculations and validates tensor dimensions and finite values.

## Required parity tests before activation

1. [x] Train/refit the compact GRU-16 on base_15m only, using training plus validation history and never loading the retired historical holdout. The refit epoch count is fixed to the median best epoch from the pre-registered compact walk-forward folds; it is not optimized against prospective data.
2. [x] Export the exact model tensors and scaler metadata from that dedicated model to `compact_gru16_candidate.json`. The legacy `model.pt` is not reused.
3. [ ] Build a deterministic fixture containing actual GRAMUSDT 15m candle windows and the exact Python feature output for those windows.
4. [ ] Save PyTorch logits/probabilities for multiple windows, including flat, rising, falling, and high-volatility examples. Include boundary and non-finite-input rejection cases.
5. [ ] Compare JS and PyTorch feature rows, hidden states, logits, and corrected probability_up. Initial acceptance tolerance: absolute error no greater than 1e-6 for float64 reference fixtures and 1e-5 for float32 exported tensors. Investigate any larger error; do not widen tolerances to force a pass.
6. [x] Implement the JavaScript base_15m feature builder and an isolated candidate inference wrapper. [ ] Still required: verify feature parity for warm-up, EMA, RSI degenerate windows, ATR, rolling sample standard deviation, volume change, missing-value handling, and exact feature ordering. No forecast until both feature and model parity pass.
7. [ ] Only after parity, add a separately versioned candidate inference path that writes immutable paper forecasts. Keep forecast creation behind an explicit disabled-by-default gate until all parity tests pass.

## Safety and promotion

- Only GRAMUSDT 15m is supported.
- Historical holdout remains retired and must not be loaded or scored.
- Threshold 0.60 is a fixed research observation setting, not a validated trading threshold.
- No Champion promotion is authorized by parity.
- Prospective paper-forward evidence is required after inference parity.
- Exchange order execution remains disabled.