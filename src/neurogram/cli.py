import argparse
import json
from pathlib import Path

from .config import load_config
from .data import download_klines
from .training import train_experiment


def main():
    parser = argparse.ArgumentParser(prog="neurogram")
    sub = parser.add_subparsers(dest="command", required=True)
    data_cmd = sub.add_parser("data")
    data_sub = data_cmd.add_subparsers(dest="data_command", required=True)
    download = data_sub.add_parser("download")
    download.add_argument("--days", type=int, default=180)
    train = sub.add_parser("train")
    train.add_argument("--data", default="data/gramusdt_15m.csv")
    train.add_argument("--output", default="artifacts/current")
    report = sub.add_parser("report")
    report.add_argument("--input", default="artifacts/current/experiment.json")
    args = parser.parse_args()
    config = load_config()
    if args.command == "data":
        frame = download_klines(args.days, config["market"]["interval"])
        Path("data").mkdir(exist_ok=True)
        frame.to_csv("data/gramusdt_15m.csv", index=False)
        print(f"Saved {len(frame)} GRAMUSDT candles")
    elif args.command == "train":
        result = train_experiment(args.data, output_dir=args.output)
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
