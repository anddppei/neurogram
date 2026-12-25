# GRAMUSDT 15m GRU inference parity gate

## Current state

The tgcloud/lib/gru.js module contains an isolated, dependency-free forward-pass kernel for a single-layer, unidirectional torch.nn.GRU(batch_first=True) followed by the existing two-class linear head. Its gate order and reset-after candidate calculation match PyTorch's GRU equations.

The kernel is not imported by the scheduled task, status endpoint, Mini App, or forecast writer. It cannot create forecasts. The current research artifact's model.pt remains the legacy full-context model and must not be loaded as the compact candidate.

The research pipeline now writes a separate `compact_gru16_candidate.json` after at least two compact-GRU walk-forward folds complete. It uses the median fold best-epoch count, refits on base_15m labels ending before the retired holdout, and fits its scaler only on pre-holdout feature rows. The export records the source data hash, feature order, class weights, scaler, model tensors, cutoff, and safety flags. It is an offline research artifact only.

A JavaScript `tgcloud/lib/features.js` implementation now builds the ordered base_15m technical and mathematical features, and `tgcloud/lib/candidate.js` provides a research-only inference wrapper with inverse-class-weight probability correction. Neither module is connected to scheduled collection, forecast storage, or the Mini App. A deterministic Python-generated golden fixture now checks all 17 base_15m feature values for the last three rows of a 120-candle synthetic series at 1e-9 tolerance. Actual exported-tensor forward-pass parity was also checked on the 2026-12-25 compact GRU-16 artifact: JavaScript vs PyTorch maximum absolute differences were approximately 3.99e-8 for hidden states and 3.81e-8 for logits. Full candle-to-probability parity on real historical candle windows remains outstanding.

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
3. [ ] Build a deterministic fixture containing actual GRAMUSDT 15m candle windows and the exact Python feature output for those windows. The current 120-candle feature fixture is synthetic, not actual market history.
4. [ ] Save PyTorch logits/probabilities for multiple actual candle windows, including flat, rising, falling, and high-volatility examples. Include boundary and non-finite-input rejection cases.
5. [x] Add a deterministic two-unit, three-input, four-timestep PyTorch GRU + linear-head golden fixture. JavaScript checks hidden states, logits, and softmax probability_up with 1e-6 absolute tolerance. [x] Compare the actual exported compact candidate tensors on a deterministic 64x17 normalized input sequence: max hidden/logit differences were below 4e-8, inside the 1e-5 acceptance tolerance. [ ] Still required: reproducible end-to-end candle-to-probability parity across multiple real market windows.
6. [x] Implement the JavaScript base_15m feature builder and an isolated candidate inference wrapper. [x] Add a deterministic 120-candle fixture with Python-generated golden values for the last three rows across all 17 base features, with 1e-9 absolute tolerance. [x] Reject missing OHLCV values. [ ] Still required: verify warm-up, RSI degenerate windows, and feature ordering against additional Python fixtures.
7. [ ] Only after parity, add a separately versioned candidate inference path that writes immutable paper forecasts. Keep forecast creation behind an explicit disabled-by-default gate until all parity tests pass.

## Safety and promotion

- Only GRAMUSDT 15m is supported.
- Historical holdout remains retired and must not be loaded or scored.
- Threshold 0.60 is a fixed research observation setting, not a validated trading threshold.
- No Champion promotion is authorized by parity.
- Prospective paper-forward evidence is required after inference parity.
- Exchange order execution remains disabled.