def net_round_trip_return(direction: int, gross_return: float,
                           fee_rate_per_side: float, slippage_rate_per_side: float) -> float:
    """Return after entry+exit fee and slippage assumptions."""
    costs = 2 * (fee_rate_per_side + slippage_rate_per_side)
    return direction * gross_return - costs

def classification_metrics(y_true, probabilities):
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }
