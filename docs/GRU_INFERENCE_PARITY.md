# GRAMUSDT 15m GRU inference parity gate

## Current state

The tgcloud/lib/gru.js module contains an isolated, dependency-free forward-pass kernel for a single-layer, unidirectional torch.nn.GRU(batch_first=True) followed by the existing two-class linear head. Its gate order and reset-after candidate calculation match PyTorch's GRU equations.

The kernel is not imported by the scheduled task, status endpoint, Mini App, or forecast writer. It cannot create forecasts. The current research artifact's model.pt remains the legacy full-context model and must not be loaded as the compact candidate.

The research pipeline now writes a separate `compact_gru16_candidate.json` after at least two compact-GRU walk-forward folds complete. It uses the median fold best-epoch count, refits on base_15m labels ending before the retired holdout, and fits its scaler only on pre-holdout feature rows. The export records the source data hash, feature order, class weights, scaler, model tensors, cutoff, and safety flags. It is an offline research artifact only.

A JavaScript `tgcloud/lib/features.js` implementation now builds the ordered base_15m technical and mathematical features, and `tgcloud/lib/candidate.js` provides a research-only inference wrapper with inverse-class-weight probability correction. Neither module is connected to scheduled collection, forecast storage, or the Mini App. A deterministic Python-generated golden fixture checks all 17 base_15m feature values for the last three rows of a 120-candle synthetic series at 1e-9 tolerance. A separate real-market fixture now uses 464 actual OKX GRAMUSDT 15m candles and checks the final row of all 17 features against the Python reference at 1e-6 tolerance. The actual exported-tensor forward-pass parity was checked on the 2026-12-25 compact GRU-16 artifact: JavaScript vs PyTorch maximum absolute differences were approximately 3.99e-8 for hidden states and 3.81e-8 for logits on a deterministic normalized 64x17 sequence. Full 64-row real-candle feature-window parity is now checked in CI with a quantized checksum. Actual-candidate candle-to-corrected-probability parity is now covered in CI for one 464-candle real-market window using the committed exported candidate reference fixture. Four-regime rising/falling/sideways/high-volatility parity remains an additional local verification, not a CI gate.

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
3. [~] Add a deterministic fixture with 464 actual OKX GRAMUSDT 15m candles and Python reference values for the final 17-feature row; JavaScript test passes at 1e-6 tolerance. Full 64x17 Python-reference parity is now checked through a SHA-256 checksum over all 1,088 values quantized to 1e-4; the test uses the same 464 real candles and verifies the entire model window.
4. [~] PyTorch logits/probabilities for rising, falling, sideways, and high-volatility real-candle windows were compared locally against the repository's actual JavaScript inference path. The four-window fixture is not committed to CI. Warm-up and RSI-degenerate boundary tests are now in CI; broader non-finite-input rejection coverage remains a separate test gap.
5. [x] Add a deterministic two-unit, three-input, four-timestep PyTorch GRU + linear-head golden fixture. JavaScript checks hidden states, logits, and softmax probability_up with 1e-6 absolute tolerance. [x] Compare the actual exported compact candidate tensors on a deterministic 64x17 normalized input sequence: max hidden/logit differences were below 4e-8, inside the 1e-5 acceptance tolerance. [x] Commit an actual exported candidate reference and add an end-to-end CI test on a 464-candle real OKX GRAMUSDT window; JavaScript logits, raw probability, and corrected probability match PyTorch within 1e-5. Four-regime parity remains local-only.
6. [x] Implement the JavaScript base_15m feature builder and an isolated candidate inference wrapper. [x] Add a deterministic 120-candle synthetic fixture with Python-generated golden values for the last three rows across all 17 base features, with 1e-9 absolute tolerance. [x] Add a 464-candle real-OKX fixture and verify the final row across all 17 features at 1e-6 tolerance. [x] Reject missing OHLCV values. [x] Test warm-up behavior at the 20/21-candle boundary and all-gain/all-loss RSI windows for finite outputs. Broader non-finite-input rejection coverage remains a separate test gap.
7. [ ] With the latest candidate's single-window end-to-end parity CI gate now passing, add a separately versioned TGCloud inference-only observation path first. It must not write forecasts. A later paper-forecast writer remains a separate change behind an explicit disabled-by-default gate and requires prospective review.

## Safety and promotion

- Only GRAMUSDT 15m is supported.
- Historical holdout remains retired and must not be loaded or scored.
- Threshold 0.60 is a fixed research observation setting, not a validated trading threshold.
- No Champion promotion is authorized by parity.
- Prospective paper-forward evidence is required after inference parity.
- Exchange order execution remains disabled.

## Verification record — 2026-12-25

- GitHub Actions run `51745159899` for commit `5e1a4a1253fe063ef01ee528fe1d14323b925ade` completed successfully: both `python-tests` (pytest and Ruff) and `tgcloud-check` (TGCloud checks, Node tests, Mini App syntax) passed.
- The real-market feature-row fixture is a test-only change; no TGCloud runtime deployment was needed.
- Forecast creation remains disabled; real orders remain disabled. No Champion promotion is authorized.


- GitHub Actions run `51746827406` for commit `908b54bf9eef63243d7ac4ffdeadc09194977b32` completed successfully: both `python-tests` (pytest and Ruff) and `tgcloud-check` (TGCloud checks, Node tests, Mini App syntax) passed.
- Exploratory local cross-runtime check on the actual rising-market GRAMUSDT window ending 2026-12-05 17:45 UTC: the exported compact-GRU-16 tensors were evaluated with the JavaScript GRU equations using the Python-reference 64x17 feature sequence. JavaScript logits were [0.5647857726, 0.3533441731] versus PyTorch [0.5647857189, 0.3533441424]; raw P(up) differed by 1.44e-9 and corrected P(up) by 1.43e-9. This confirms the actual candidate tensor math on one real window, but it does not yet test the repository's JavaScript candle-to-feature path in the same end-to-end assertion, is not a committed CI fixture, and is not evidence of predictive performance.
- End-to-end local parity now exercises the repository's actual JavaScript `inferCompactCandidate` path on the full historical OKX GRAMUSDT 15m candle series and the actual exported compact-GRU-16 candidate. Four windows cover rising, falling, sideways, and high-volatility regimes. Against PyTorch references generated from the same causal Python feature history, maximum absolute logit difference was 5.37e-8, raw-probability difference 1.44e-8, and corrected-probability difference 1.45e-8. The JavaScript result continued to report `forecastCreationEnabled=false`, `realOrdersEnabled=false`, and `thresholdIsValidated=false` in every window. This is a local reproducibility check using the exact current source modules and artifact; the full 18,239-candle/model fixture is not committed to CI, so the four-window actual-candidate end-to-end check remains a recorded local verification rather than a CI gate.
- Next parity gate: package the four-window real-candle plus candidate-weight reference into a compact deterministic CI fixture, then add explicit warm-up/RSI-degenerate boundary fixtures. The existing local run already compared the repository's `inferCompactCandidate` against PyTorch across rising, falling, sideways, and high-volatility windows. Forecast creation and real orders remain disabled.

- The 64x17 real-candle window checksum was added in commit `d7c4468`; it compares all 1,088 Python/JavaScript feature values after 1e-4 quantization. This is a whole-window regression check, not yet full actual-candidate inference parity.

- GitHub Actions run `51748614325` for code commit `6fc8dc3ff97f9da32eef475451dc9089c7d9066f` completed successfully: both `python-tests` (dependency installation, pytest, Ruff) and `tgcloud-check` (TGCloud checks, Node tests, Mini App syntax) passed. The two subsequent commits only reconciled documentation wording; no runtime or test code changed.


## Verification record — actual-candidate CI gate

- GitHub Actions run `51751062946` completed successfully for the actual-candidate reference test commit: `python-tests` passed dependency installation, `pytest -q`, and Ruff; `tgcloud-check` passed TGCloud checks, Node tests, and Mini App syntax.
- The TGCloud suite includes the actual exported GRU candidate vs PyTorch test on a real 464-candle GRAMUSDT 15m window. The committed reference contains candidate tensors and expected PyTorch outputs; the test verifies logits, raw probability, and class-weight-corrected probability within 1e-5.
- The same run includes feature warm-up and RSI all-gain/all-loss boundary tests. Four-regime inference parity remains locally verified only and is not represented as a CI gate.
- This is numerical implementation parity, not evidence of predictive edge. Forecast creation, Champion promotion, and real orders remain disabled.


## Verification record — latest candidate end-to-end CI gate (2026-12-25)

- GitHub Actions run `51757304291` for commit `0d3e4ed5e204a3a96838e26e3fe84b12ef6c1961` completed successfully. Both `python-tests` (dependency installation, pytest, Ruff) and `tgcloud-check` (TGCloud checks, TGCloud tests, Mini App syntax) passed.
- The TGCloud suite now includes the latest exported compact GRU-16 candidate, SHA-256 `e3df98d109178508a9908a99916f6e648c63140047b7917c7866fffa48f5985e`, tested end-to-end through the repository's actual candle-to-feature-to-scaler-to-GRU inference path on 100 contiguous real OKX GRAMUSDT 15m candles. JavaScript logits, raw probability, and class-weight-corrected probability are checked against the PyTorch reference at 1e-5 tolerance.
- The test also asserts the research-only safety state: `thresholdIsValidated=false`, `forecastCreationEnabled=false`, `realOrdersEnabled=false`, and `state=research_inference_only`.
- This closes the latest-candidate single-window end-to-end numerical parity CI gate. It does not establish predictive edge, validate a trading threshold, or authorize Champion promotion. Four-regime parity remains a local verification rather than a CI gate. Forecast creation and real orders remain disabled.


## Current implementation boundary after latest parity

The latest candidate's end-to-end parity is now a CI gate (100 contiguous real OKX GRAMUSDT 15m candles; run `51757304291`). This closes numerical parity for the tested window, not runtime integration or strategy validation. The scheduled TGCloud task still only ingests closed candles and settles any previously recorded forecasts; it does not load the candidate or run inference. The next safe step is a separate inference-only observation integration with immutable run logging and all forecast/order creation disabled. The candidate remains unpromoted and the retired holdout remains closed.
