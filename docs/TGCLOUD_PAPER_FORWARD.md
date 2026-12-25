# TGCloud paper-forward data journal

## Runtime contract

NEUROGRAM uses Telegram Serverless (TGCloud) modules and its built-in SQLite database. Runtime modules are ES modules under `tgcloud/`; only the TGCloud SDK and relative project imports are available in the serverless isolate.

The schema is declared in `tgcloud/schema.js`. Code deployment and database migration are separate operations. Review the additive migration before applying it.

## Current scheduled cycle

`tgcloud.jsonc` declares `gramusdt-paper-cycle` every 15 minutes UTC. The task:

1. Fetches public OKX `GRAM-USDT-SWAP` 15m candles.
2. Keeps only rows with OKX `confirm=1` whose candle close time has passed.
3. Stores each candle once under a deterministic candle ID and retains the original payload plus SHA-256 digest.
4. Refuses to overwrite a previously stored candle if the source payload hash changes.
5. Settles due shadow forecasts only against the exact candle whose close time equals the forecast target time.
6. Appends a deterministic settlement event before marking the forecast projection as settled. Retries cannot create a second settlement event for the same forecast.
7. Records each task cycle in `system_runs`.

The database has separate market-candle, forecast, append-only event, and system-run tables. The Mini App endpoints read status and settled metrics from these tables. No order endpoints or exchange credentials exist.

## Important current limitation: model inference

The TGCloud JavaScript runtime does not run the Python/PyTorch training environment or load `model.pt` directly. This first integration stage deliberately enables durable candle ingestion and settlement of already-recorded shadow forecasts, but does **not** create new forecasts. The status endpoint explicitly reports `forecastGeneration=disabled_until_verified_model_inference_is_deployed`.

Before paper-forward can collect forecast outcomes, the approved model must be exported with its exact feature list, scaler parameters, GRU weights, architecture, and model/config/code hashes into a runtime format that can be evaluated in the TGCloud JavaScript isolate. The feature calculations and probability output must be parity-tested against Python on fixed historical fixtures. No forecast should be emitted until that parity test passes and the candidate is explicitly selected for paper-only observation.

The current GRU-16 comparison is an internal research diagnostic, not a deployed candidate artifact. It is not automatically promoted. The retired historical holdout remains unavailable for tuning.

## Deploy and migrate

### GitHub Actions deployment (recommended)

1. Enable Telegram Serverless for the bot in @BotFather → select the bot → Serverless.
2. In the Serverless menu, open CLI Access and create/copy the TGCloud CLI access token. This is distinct from the Telegram Bot API token. Never paste it into chat or commit it.
3. In GitHub, open this repository → Settings → Secrets and variables → Actions → New repository secret. Name it exactly `TGCLOUD_TOKEN` and paste the CLI access token as its value.
4. The prepared GitHub Actions workflow deploys TGCloud modules, Mini App files and the 15-minute schedule, applies safe additive schema changes, runs one OKX ingestion smoke test, and prints task/schedule status on the next relevant push. You can also start it manually from Actions → Deploy TGCloud → Run workflow.

### Local CLI alternative

1. Authenticate with `npx tgcloud login` and verify the linked bot/project.
2. Run `npx tgcloud status` and review `npx tgcloud diff`.
3. Run `npx tgcloud push` to deploy modules and the 15-minute schedule.
4. Run `npx tgcloud migrate --safe` to apply safe additive tables and indexes.
5. Run `npx tgcloud run tasks/gramResearch '{}'` and inspect the returned cycle summary.
6. Run `npx tgcloud tasks` and `npx tgcloud status` to verify the schedule and deployment.

The GitHub repository currently contains the code only. A successful GitHub CI run does not mean TGCloud deployment, migration, or scheduled execution has occurred.
