# Reproducible research artifacts

Each successful GRAMUSDT/15m OKX research run retains its exact downloaded
closed-candle inputs under `market_data/`:

- `1m.csv`, `5m.csv`, `15m.csv`, `1H.csv`, `4H.csv`, `1D.csv`, and `1W.csv`
  when the corresponding interval is returned by OKX.
- `model.pt`: the research candidate weights.
- `experiment.json`: training, validation, walk-forward, and paper diagnostics.
- `run_manifest.json`: source instrument, time coverage, per-file SHA-256,
  configuration hash, source commit, and candidate status.

The manifest's `data_files` map records each relative path, SHA-256 digest,
and candle count. The `timeframes` section repeats the corresponding data
file reference and coverage. The top-level `data_sha256` identifies the
15-minute training input.

These files make a run auditable and allow the same downloaded inputs to be
replayed without silently fetching a different market history. They do not
prove that OKX will serve identical historical candles forever; the retained
snapshot and hashes identify exactly what this run used.

Research workflow artifacts are uploaded from `artifacts/runs/`. The GitHub
Actions workflow currently retains uploaded artifacts for 30 days, so this is
run-level reproducibility within the artifact retention window, not a permanent
database. No live orders are enabled and no candidate is automatically
promoted to Champion.
