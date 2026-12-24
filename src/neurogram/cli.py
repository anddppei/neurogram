import argparse
from pathlib import Path
from .config import load_config
from .data import download_klines

def main():
    parser = argparse.ArgumentParser(prog="neurogram")
    sub = parser.add_subparsers(dest="command", required=True)
    data_cmd = sub.add_parser("data")
    data_sub = data_cmd.add_subparsers(dest="data_command", required=True)
    download = data_sub.add_parser("download")
    download.add_argument("--days", type=int, default=180)
    sub.add_parser("train")
    sub.add_parser("report")
    args = parser.parse_args()
    config = load_config()
    if args.command == "data":
        frame = download_klines(args.days, config["market"]["interval"])
        Path("data").mkdir(exist_ok=True)
        frame.to_csv("data/gramusdt_15m.csv", index=False)
        print(f"Saved {len(frame)} GRAMUSDT candles")
    elif args.command == "train":
        raise SystemExit("Training pipeline is being implemented; no model was trained.")
    else:
        raise SystemExit("No experiment report exists yet.")
    
if __name__ == "__main__":
    main()
