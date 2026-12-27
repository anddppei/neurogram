import argparse
import json
from pathlib import Path

from .config import load_config
from .data import download_klines
from .research import build_seed_comparison_summary, create_dataset_snapshot, run_research
from .training import train_experiment
from .btc_context import create_btc_context_snapshot
from .btc_experiment import run_btc_context_comparison
from .btc_regime import run_btc_regime_study
from .label_study import run_triple_barrier_cost_study
from .ternary_gru import run_ternary_gru_study
from .tree_benchmark import run_tree_model_benchmark
from .candle_ablation import run_candle_structure_ablation
from .open_interest_volatility import run_open_interest_volatility_study


def main():
    parser = argparse.ArgumentParser(prog="neurogram")
    sub = parser.add_subparsers(dest="command", required=True)
    data_cmd = sub.add_parser("data")
    data_sub = data_cmd.add_subparsers(dest="data_command", required=True)
    download = data_sub.add_parser("download")
    download.add_argument("--days", type=int, default=190)
    download.add_argument("--source", choices=("okx",), default="okx")
    train = sub.add_parser("train")
    train.add_argument("--data", default="data/gramusdt_15m.csv")
    train.add_argument("--output", default="artifacts/current")
    run = sub.add_parser("run", help="download history and create a versioned paper run")
    run.add_argument("--days", type=int, default=190)
    run.add_argument("--source", choices=("okx",), default="okx")
    run.add_argument("--runs-dir", default="artifacts/runs")
    run.add_argument("--seed", type=int, default=None,
                     help="Override the configured training seed for reproducible comparisons")
    compare = sub.add_parser("compare-seeds", help="Train multiple seeds against one frozen GRAMUSDT dataset")
    compare.add_argument("--days", type=int, default=190)
    compare.add_argument("--source", choices=("okx",), default="okx")
    compare.add_argument("--seeds", default="42,123,2026")
    compare.add_argument("--runs-dir", default="artifacts/runs")
    compare.add_argument("--dataset-dir", default="artifacts/datasets/gramusdt-15m")
    compare.add_argument("--summary", default="artifacts/seed-comparison.json")
    btc_context = sub.add_parser(
        "btc-context-data",
        help="Create immutable GRAMUSDT + BTC research-only context dataset (no training)",
    )
    btc_context.add_argument("--days", type=int, default=190)
    btc_context.add_argument("--output", default="artifacts/datasets/gram-btc-context")
    btc_compare = sub.add_parser(
        "btc-context-compare",
        help="Compare frozen GRAM-only and GRAM+BTC GRU-16 candidates using pre-holdout data only",
    )
    btc_compare.add_argument("--dataset", default="artifacts/datasets/gram-btc-context")
    btc_compare.add_argument("--output", default="artifacts/btc-context-comparison")
    btc_compare.add_argument("--seed", type=int, default=42)
    btc_regime = sub.add_parser(
        "btc-regime-study",
        help="Evaluate a fixed causal BTC stress gate for GRAMUSDT using pre-holdout data only",
    )
    btc_regime.add_argument("--dataset", default="artifacts/datasets/gram-btc-context")
    btc_regime.add_argument("--output", default="artifacts/btc-regime-study")
    label_study = sub.add_parser(
        "triple-barrier-study",
        help="Compare fixed-horizon and Triple Barrier labels plus a fixed cost-aware paper gate",
    )
    label_study.add_argument("--data", default="data/gramusdt_15m.csv")
    label_study.add_argument("--output", default="artifacts/triple-barrier-cost-study")
    ternary_study = sub.add_parser(
        "ternary-gru-study",
        help="Compare three-class GRU16 and multinomial logistic with explicit abstention",
    )
    ternary_study.add_argument("--data", default="data/gramusdt_15m.csv")
    ternary_study.add_argument("--output", default="artifacts/ternary-gru-study")
    ternary_study.add_argument("--seed", type=int, default=42)
    tree_benchmark = sub.add_parser(
        "tree-model-benchmark",
        help="Compare fixed XGBoost and CatBoost models against logistic regression on GRAMUSDT",
    )
    tree_benchmark.add_argument("--data", default="data/gramusdt_15m.csv")
    tree_benchmark.add_argument("--output", default="artifacts/tree-model-benchmark")
    candle_ablation = sub.add_parser(
        "candle-structure-ablation",
        help="Compare base GRAM features with causal candle anatomy and volume features",
    )
    candle_ablation.add_argument("--data", default="data/gramusdt_15m.csv")
    candle_ablation.add_argument("--output", default="artifacts/candle-structure-ablation")
    oi_study = sub.add_parser(
        "open-interest-volatility-study",
        help="Test whether finalized GRAMUSDT OI adds value for next-four-bar volatility",
    )
    oi_study.add_argument("--data", default="data/gramusdt_15m_with_oi.csv")
    oi_study.add_argument("--output", default="artifacts/open-interest-volatility-study")
    ppo = sub.add_parser("ppo-research", help="Run isolated PPO GRAMUSDT paper research (optional RL extra)")
    ppo.add_argument("--data", default="data/gramusdt_15m.csv")
    ppo.add_argument("--output", default="artifacts/ppo-research")
    ppo.add_argument("--timesteps", type=int, default=50_000)
    ppo.add_argument("--seed", type=int, default=42)
    report = sub.add_parser("report")
    report.add_argument("--input", default="artifacts/current/experiment.json")
    args = parser.parse_args()
    config = load_config()
    if args.command == "data":
        frame = download_klines(args.days, config["market"]["interval"], args.source)
        Path("data").mkdir(exist_ok=True)
        frame.to_csv("data/gramusdt_15m.csv", index=False)
        print(f"Saved {len(frame)} GRAMUSDT candles from {args.source}")
    elif args.command == "train":
        result = train_experiment(args.data, output_dir=args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "run":
        result = run_research(
            days=args.days, runs_dir=args.runs_dir, source=args.source, seed=args.seed
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "compare-seeds":
        try:
            seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        except ValueError as exc:
            raise SystemExit("--seeds must be comma-separated integers") from exc
        if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 or seed > 2_147_483_647 for seed in seeds):
            raise SystemExit("--seeds must contain unique integers between 0 and 2147483647")
        snapshot = create_dataset_snapshot(days=args.days, dataset_dir=args.dataset_dir, source=args.source)
        results = []
        for seed in seeds:
            results.append(run_research(days=args.days, runs_dir=args.runs_dir, source=args.source, seed=seed, dataset_dir=args.dataset_dir))
        try:
            summary = build_seed_comparison_summary(snapshot, results, seeds)
        except ValueError as exc:
            raise SystemExit(f"Seed comparison aborted: {exc}") from exc
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "btc-context-data":
        result = create_btc_context_snapshot(days=args.days, output_dir=args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "btc-context-compare":
        result = run_btc_context_comparison(
            dataset_dir=args.dataset, output_dir=args.output, seed=args.seed,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "btc-regime-study":
        result = run_btc_regime_study(
            dataset_dir=args.dataset, output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "triple-barrier-study":
        result = run_triple_barrier_cost_study(
            data_path=args.data,
            output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "ternary-gru-study":
        result = run_ternary_gru_study(
            data_path=args.data,
            output_dir=args.output,
            seed=args.seed,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "tree-model-benchmark":
        result = run_tree_model_benchmark(
            data_path=args.data,
            output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "candle-structure-ablation":
        result = run_candle_structure_ablation(
            data_path=args.data,
            output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "open-interest-volatility-study":
        result = run_open_interest_volatility_study(
            data_path=args.data,
            output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "ppo-research":
        from .rl_research import train_ppo_research
        result = train_ppo_research(
            data_path=args.data,
            output_dir=args.output,
            total_timesteps=args.timesteps,
            seed=args.seed,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        path = Path(args.input)
        if not path.exists():
            raise SystemExit("No experiment report exists. Run data download and train first.")
        result = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps({"symbol": result["symbol"], "paper_only": result["paper_only"],
                          "validation": result["validation"], "test": result["test"],
                          "champion_activated": result["champion_activated"]},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
