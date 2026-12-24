import numpy as np
import pandas as pd


def make_labels(
    candles: pd.DataFrame,
    horizon: int = 4,
    neutral_band: float = 0.001,
    fee_rate_per_side: float = 0.0,
    slippage_rate_per_side: float = 0.0,
    min_net_edge: float = 0.0,
):
    """Label only moves clearing round-trip costs plus a minimum net edge."""
    costs = 2 * (fee_rate_per_side + slippage_rate_per_side)
    hurdle = max(neutral_band, costs + min_net_edge)
    future_return = candles["close"].shift(-horizon) / candles["close"] - 1
    labels = pd.Series(
        np.where(future_return > hurdle, 1,
                 np.where(future_return < -hurdle, 0, np.nan)),
        index=candles.index,
        name="label",
    )
    return labels


def chronological_splits(frame: pd.DataFrame, train_fraction=0.70, validation_fraction=0.15):
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("A non-empty untouched test split is required")
    n = len(frame)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    return frame.iloc[:train_end], frame.iloc[train_end:validation_end], frame.iloc[validation_end:]
