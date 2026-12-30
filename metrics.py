import numpy as np
from scipy import stats


def get_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    errors = y_pred - y_true
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))

    r2 = None
    pearson = None
    spearman = None

    if len(y_true) > 1 and np.std(y_true) > 0:
        total = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = float(1.0 - np.sum(errors ** 2) / total)

        if np.std(y_pred) > 0:
            pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
            spearman = float(stats.spearmanr(y_true, y_pred).statistic)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
    }
