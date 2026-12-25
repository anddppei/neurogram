"""Cost-aware and probabilistic evaluation helpers for GRAMUSDT research."""


def net_round_trip_return(direction: int, gross_return: float,
                          fee_rate_per_side: float, slippage_rate_per_side: float) -> float:
    """Return after entry+exit fee and slippage assumptions."""
    costs = 2 * (fee_rate_per_side + slippage_rate_per_side)
    return direction * gross_return - costs


def classification_metrics(y_true, probabilities, calibration_bins: int = 10):
    """Return threshold and probability-quality diagnostics for binary outcomes.

    Calibration bins are fixed-width descriptive buckets, not a threshold search.
    Brier score and log loss evaluate the probabilities themselves; ECE summarizes
    the weighted absolute gap between mean confidence and observed frequency.
    """
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    labels = np.asarray(y_true)
    probs = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or probs.ndim != 1 or labels.size != probs.size:
        raise ValueError("Labels and probabilities must be non-empty one-dimensional arrays of equal length")
    if labels.size == 0:
        raise ValueError("Labels and probabilities cannot be empty")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must contain only binary values 0 and 1")
    labels = labels.astype(np.int64, copy=False)
    if not np.isfinite(probs).all() or ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1")
    if (not isinstance(calibration_bins, int) or isinstance(calibration_bins, bool)
            or calibration_bins < 1):
        raise ValueError("calibration_bins must be a positive integer")

    predictions = (probs >= 0.5).astype(int)
    clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    brier_score = float(np.mean((probs - labels) ** 2))
    binary_log_loss = float(-np.mean(
        labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)
    ))

    bin_indices = np.minimum(
        np.floor(probs * calibration_bins).astype(int), calibration_bins - 1
    )
    calibration = []
    expected_calibration_error = 0.0
    for index in range(calibration_bins):
        mask = bin_indices == index
        count = int(mask.sum())
        if not count:
            continue
        mean_probability = float(probs[mask].mean())
        observed_rate = float(labels[mask].mean())
        expected_calibration_error += (
            count / labels.size * abs(mean_probability - observed_rate)
        )
        calibration.append({
            "lower_bound": index / calibration_bins,
            "upper_bound": (index + 1) / calibration_bins,
            "count": count,
            "mean_probability": mean_probability,
            "observed_positive_rate": observed_rate,
        })

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "brier_score": brier_score,
        "log_loss": binary_log_loss,
        "expected_calibration_error": float(expected_calibration_error),
        "calibration_bins": calibration,
        "calibration_bin_count": calibration_bins,
    }
