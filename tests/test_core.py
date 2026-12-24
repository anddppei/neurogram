import pandas as pd
import pytest
from neurogram.config import load_config
from neurogram.features import build_features
from neurogram.dataset import chronological_splits, make_labels
from neurogram.evaluation import net_round_trip_return

def test_config_is_gram_only():
    cfg = load_config()
    assert cfg["market"]["symbol"] == "GRAMUSDT"
    assert cfg["evaluation"]["paper_only"] is True

def test_feature_builder_is_causal_shape():
    candles = pd.DataFrame({
        "open": [1.0+i for i in range(80)],
        "high": [1.2+i for i in range(80)],
        "low": [0.8+i for i in range(80)],
        "close": [1.1+i for i in range(80)],
        "volume": [100+i for i in range(80)]
    })
    features = build_features(candles)
    assert len(features) == len(candles)
    assert "ema_gap_21" in features

def test_chronological_split():
    frame = pd.DataFrame({"x": range(100)})
    train, validation, test = chronological_splits(frame)
    assert train.x.max() < validation.x.min()
    assert validation.x.max() < test.x.min()

def test_holdout_is_nonempty():
    with pytest.raises(ValueError):
        chronological_splits(pd.DataFrame({"x": range(10)}), .8, .2)

def test_costs_are_deducted():
    assert net_round_trip_return(1, .01, .001, .001) == pytest.approx(.006)
