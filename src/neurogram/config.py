from pathlib import Path
import yaml

ALLOWED_SYMBOL = "GRAMUSDT"

def load_config(path: str | Path = "configs/default.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    symbol = str(config.get("market", {}).get("symbol", "")).upper()
    if symbol != ALLOWED_SYMBOL:
        raise ValueError(f"NEUROGRAM supports {ALLOWED_SYMBOL} only; got {symbol!r}")
    if config.get("evaluation", {}).get("paper_only") is not True:
        raise ValueError("This release is paper-only; paper_only must remain true")
    return config
