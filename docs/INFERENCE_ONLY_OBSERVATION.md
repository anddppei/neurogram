# Inference-only observation stage

## Scope and safety contract

This stage connects the pinned compact GRU-16 candidate to the existing 15-minute GRAMUSDT research cycle. It performs inference on the latest fully closed OKX candle window and stores one immutable observation per model hash and candle ID.

- Instrument: OKX `GRAM-USDT-SWAP`; project symbol `GRAMUSDT`; timeframe `15m` only.
- Candidate SHA-256: `e3df98d109178508a9908a99916f6e648c63140047b7917c7866fffa48f5985e`.
- Model inference is observational only. It does not create shadow forecasts, strategy positions, orders, or exchange requests beyond public market-data retrieval.
- `thresholdIsValidated=false`, `forecastCreationEnabled=false`, and `realOrdersEnabled=false` remain enforced.
- The retired historical holdout is not reopened or used for calibration.

## Candidate delivery

The deploy workflow downloads the immutable research artifact from GitHub Actions artifact ID `17836261849` (research run `51751730153`). Before staging the model into the TGCloud bundle, it verifies the exact candidate file SHA-256, GRAMUSDT/15m scope, paper-only flag, and disabled forecast/order flags. It generates `tgcloud/lib/candidateModel.js` in the runner workspace; the generated model file is not committed as a second, potentially divergent copy.

This artifact is retention-limited by GitHub Actions. If it expires or becomes unavailable, deployment fails closed before TGCloud push. Preserve the original research artifact or publish a durable immutable model release before the artifact retention deadline.

## Observation storage

The additive `inference_observations` table records:

- deterministic observation ID = model SHA-256 + source candle ID;
- model hash, symbol, interval, candle ID, candle close time, and source candle hash;
- two logits, raw probability-up, class-weight-corrected probability-up, and observation threshold;
- creation timestamp.

Repeated scheduled executions for the same candle are idempotent. If the same observation ID is presented with a changed candle hash or inference output, the store rejects it rather than overwriting the original record.

The task summary in `system_runs.details` records the model hash, observation ID, probability outputs, and whether a new observation was inserted. The status endpoint exposes the latest inference and total observation count.

## Rollout and acceptance

1. CI must pass before merge.
2. The main-branch deployment downloads and verifies the pinned model artifact, deploys TGCloud modules, applies the additive migration, and runs one ingestion/inference smoke cycle.
3. Verify that the deployment reports the exact candidate hash and creates one observation for the latest closed candle.
4. Verify a repeated run on the same candle inserts no duplicate.
5. Observe prospective outcomes over a separately defined paper-forward period. Do not select thresholds or promote Champion from this observation-only stage.

A successful deployment or a high predicted probability is not evidence of profitability. This stage only verifies runtime execution and begins collecting prospective model observations.


## Mini App

The Mini App status view distinguishes an active inference-observation model from an unconnected model. It displays the number of immutable observations and the latest corrected probability-up. The probability is an uncalibrated model output for research display only; it is not a trade signal or an instruction to enter a position.
