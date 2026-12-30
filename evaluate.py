# Evaluate a saved checkpoint on the fixed KIBA test fold.
# Run: python evaluate.py --fold 0     (a cross validation fold)
#      python evaluate.py --fold all   (the model trained on all training folds)

import argparse
import csv
import json

import torch
from torch_geometric.loader import DataLoader

from data import KibaDataset
from metrics import get_metrics
from model import MainNetwork
from settings import (
    CHECKPOINT_DIR,
    EDGE_DIM,
    EVAL_BATCH_SIZE,
    FEATURE_SIZE,
    RESULTS_DIR,
)
from train import evaluate_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fold", default="0", help="fold number 0-4, or 'all' for the full model"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.fold == "all":
        name = "all"
        checkpoint_file = CHECKPOINT_DIR / "all" / "model.pt"
    else:
        name = f"fold_{args.fold}"
        checkpoint_file = CHECKPOINT_DIR / name / "best.pt"

    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)

    model = MainNetwork(FEATURE_SIZE, EDGE_DIM).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_data = KibaDataset("test")
    test_loader = DataLoader(
        test_data, batch_size=EVAL_BATCH_SIZE, shuffle=False
    )

    y_true, y_pred = evaluate_model(model, test_loader, device)
    metrics = get_metrics(y_true, y_pred)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_file = RESULTS_DIR / f"{name}_test_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    predictions_file = RESULTS_DIR / f"{name}_test_predictions.csv"
    with open(predictions_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["interaction_id", "drug_id", "protein_id", "actual", "predicted", "residual"]
        )
        for row, actual, predicted in zip(test_data.rows, y_true, y_pred):
            writer.writerow(
                [
                    row["interaction_id"],
                    row["drug_id"],
                    row["protein_id"],
                    actual,
                    predicted,
                    actual - predicted,
                ]
            )

    print(f"Test samples: {len(y_true)}")
    print(f"MSE: {metrics['mse']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"R2: {metrics['r2']}")
    print(f"Pearson: {metrics['pearson']}")
    print(f"Spearman: {metrics['spearman']}")
    print("Saved metrics:", metrics_file)
    print("Saved predictions:", predictions_file)


if __name__ == "__main__":
    main()
