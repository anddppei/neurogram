# Real GRAMUSDT window reference — 2026-12-25

## Purpose and safety

This note records deterministic Python-side reference outputs for four actual 15m market windows from the archived research artifact. It is an inference diagnostic only: it does not estimate strategy profitability, validate the 0.60 observation threshold, reopen the retired historical holdout, authorize forecast creation, or promote a Champion.

- Instrument: OKX `GRAM-USDT-SWAP` (project symbol `GRAMUSDT`).
- Interval: 15m.
- Source research run: `51731930228`.
- Data cutoff: 2026-12-25 05:30 UTC.
- Candidate SHA-256: `87cad137422db00783971ab9bb5fdb9df80a2ca0113a0bdfd895572ae2e8c067`.
- Candidate training cutoff: 2026-12-04 14:00 UTC.
- Candidate: compact GRU-16, 64-step sequence, 17 ordered `base_15m` features.
- All selected inference windows end strictly after the candidate training cutoff. No labels or post-window outcomes were used to select or tune model parameters.

## Reference methodology

The Python reference rebuilt the exact 17 exported features using the repository's causal definitions: percentage returns, EMA gaps, RSI-14, ATR percentage, 20-bar sample volatility, volume change, log return, 16-bar population realized volatility, 20-bar return and volume z-scores, efficiency ratio, range position, and volatility-adjusted momentum. It used the full available chronological candle history for EMA warm-up, forward-filled feature rows as the training pipeline does, applied the exported scaler, cast the model input to float32, then ran the exact exported GRU and linear-head tensors in PyTorch evaluation mode.

The class-weight correction was applied as recorded in the candidate:
`p_up = (q_up / w_up) / ((q_down / w_down) + (q_up / w_up))`.

Regime windows were chosen descriptively from post-cutoff candle data only:
- rising: strongest positive 64-bar close return;
- falling: strongest negative 64-bar close return;
- sideways: smallest absolute 64-bar close return;
- high volatility: highest 64-bar return standard deviation among windows separated from the rising and falling selections.

These labels describe the observed windows; they are not training labels.

## Python reference outputs

| Regime | Window end (UTC) | 64-bar close return | 64-bar return volatility | Logit down | Logit up | Raw P(up) | Corrected P(up) |
|---|---|---:|---:|---:|---:|---:|---:|
| Rising | 2026-12-05 17:45 | +13.6196% | 1.1292% | 0.564786 | 0.353344 | 0.447336 | 0.435325 |
| Falling | 2026-12-04 23:00 | -20.5256% | 1.4068% | -0.194561 | 0.269957 | 0.614086 | 0.602479 |
| Sideways | 2026-12-13 20:45 | 0.0000% | 0.2272% | -0.507861 | -0.539302 | 0.492140 | 0.479972 |
| High volatility | 2026-12-06 14:15 | +2.8113% | 0.5716% | -0.019826 | 0.037539 | 0.514337 | 0.502163 |

## Interpretation limits

The rising window produces a lower corrected upward probability than the falling window. This is a useful diagnostic observation, not evidence that the model has predictive skill or that the signal should be inverted. Four selected windows are not a statistically valid performance sample, and these outputs must not be used to adjust thresholds or model weights.

## Remaining gate

The Python reference was compared locally against the repository's actual JavaScript `inferCompactCandidate` implementation, using the full chronological candle history and exported candidate artifact. Across the four regimes, maximum absolute logit difference was 5.37e-8, raw-probability difference 1.44e-8, and corrected-probability difference 1.45e-8. This four-regime comparison remains local verification, not a CI gate. Separately, CI now contains a compact actual-candidate reference fixture and an end-to-end test on one 464-candle real GRAMUSDT 15m window; logits, raw probability, and corrected probability match PyTorch within 1e-5. GitHub Actions run `51751062946` passed both Python tests/Ruff and TGCloud checks. Forecast creation remains disabled, Champion remains unassigned, and real orders remain disabled.


## Direction-class semantics audit

A source review checked the apparent rising/falling inversion before considering any signal changes:

- `src/neurogram/dataset.py::make_labels` assigns class `1` only when the forward close return exceeds the positive hurdle (up); class `0` is assigned only below the negative hurdle (down); neutral observations remain unlabeled.
- The compact inference head returns logits in the same `[down, up]` order, and `tgcloud/lib/candidate.js` computes softmax probability from logit index 1 as `rawProbabilityUp`.
- The inverse-class-weight prior correction uses class-weight index 0 for down and index 1 for up, matching the training label order.

No class-order inversion was found in the reviewed label, export, and inference paths. Therefore, do not invert the model output or change the trading direction mapping to make these four examples look intuitive. The observed regime response remains a model-quality warning requiring broader, pre-registered diagnostics and prospective paper evidence. The separate end-to-end local comparison has since exercised the repository's JavaScript feature builder and `inferCompactCandidate` against PyTorch on four real windows (rising, falling, sideways, and high-volatility). Maximum absolute differences were 5.37e-8 for logits, 1.44e-8 for raw probability, and 1.45e-8 for corrected probability. This four-regime comparison remains local verification only; a separate single-window actual-candidate reference is now covered by CI.


## CI verification update — 2026-12-25

- Run `51751062946` completed successfully: Python dependency installation, `pytest -q`, Ruff, TGCloud validation, TGCloud Node tests, and Mini App syntax all passed.
- The CI test uses the committed actual compact-GRU-16 candidate reference and real 464-candle GRAMUSDT input to compare JavaScript inference against PyTorch. It checks logits, raw P(up), and corrected P(up) with 1e-5 tolerance.
- The four-regime figures above remain a separate local diagnostic; they are not claimed as CI coverage or predictive-performance evidence.
- Forecast generation and exchange orders remain disabled; no Champion promotion is authorized.
