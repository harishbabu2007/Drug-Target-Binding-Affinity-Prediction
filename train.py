# Train the model and validate on the KIBA folds.
# Run: python train.py            (all 5 folds, cross validation)
#      python train.py --fold 0   (one fold)
#      python train.py --fold all (one model on all training folds, no validation)

import argparse
import json
import random
from tqdm import tqdm

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from data import KibaDataset
from metrics import get_metrics
from model import MainNetwork, predict_batch
from settings import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    EDGE_DIM,
    EPOCHS,
    EVAL_BATCH_SIZE,
    FEATURE_SIZE,
    LEARNING_RATE,
    PATIENCE,
    RESULTS_DIR,
    SCHEDULER_FACTOR,
    SCHEDULER_PATIENCE,
    SEED,
    WEIGHT_DECAY,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_model(model, loader, device):
    model.eval()
    true_values = []
    predictions = []

    with torch.no_grad():
        for _, batch in enumerate(tqdm(loader)):
            batch = batch.to(device)
            output = predict_batch(model, batch)
            true_values.extend(batch.y.view(-1).cpu().numpy().tolist())
            predictions.extend(output.cpu().numpy().tolist())

    return true_values, predictions


def train_fold(fold):
    is_all = fold == "all"
    seed = SEED if is_all else SEED + fold
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data = KibaDataset("train", fold)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

    if is_all:
        val_loader = None
        save_dir = CHECKPOINT_DIR / "all"
        print(f"\nAll folds | device={device} | train={len(train_data)}")
    else:
        val_data = KibaDataset("val", fold)
        val_loader = DataLoader(val_data, batch_size=EVAL_BATCH_SIZE, shuffle=False)
        save_dir = CHECKPOINT_DIR / f"fold_{fold}"
        print(
            f"\nFold {fold} | device={device} | train={len(train_data)} "
            f"| val={len(val_data)}"
        )

    model = MainNetwork(FEATURE_SIZE, EDGE_DIM).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    scheduler = None
    if not is_all:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
            min_lr=1e-7,
        )

    save_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_epoch = -1
    best_metrics = None
    no_improve = 0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_count = 0

        for _, batch in enumerate(tqdm(train_loader)):
            batch = batch.to(device)
            prediction = predict_batch(model, batch)
            target = batch.y.view(-1).float()

            loss = F.mse_loss(prediction, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * target.numel()
            total_count += target.numel()

        train_loss = total_loss / total_count

        if is_all:
            # No validation split, so train for all epochs and keep the last model.
            print(f"Epoch {epoch + 1:03d}/{EPOCHS} | train_loss={train_loss:.4f}")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "fold": "all",
                    "seed": seed,
                    "epoch": epoch,
                    "train_loss": train_loss,
                },
                save_dir / "model.pt",
            )
            continue

        y_true, y_pred = evaluate_model(model, val_loader, device)
        metrics = get_metrics(y_true, y_pred)
        val_loss = metrics["mse"]

        scheduler.step(val_loss)

        row = {"epoch": epoch, "train_loss": train_loss}
        for key, value in metrics.items():
            row["val_" + key] = value
        history.append(row)

        line = (
            f"Epoch {epoch + 1:03d}/{EPOCHS} | train_loss={train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_rmse={metrics['rmse']:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_metrics = metrics
            no_improve = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "fold": fold,
                    "seed": seed,
                    "epoch": epoch,
                    "best_val_loss": best_loss,
                },
                save_dir / "best.pt",
            )
            print(line + "  *best*")
        else:
            no_improve += 1
            print(line)
            if no_improve >= PATIENCE:
                print(f"Early stop after epoch {epoch + 1}")
                break

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if is_all:
        result = {"fold": "all", "epochs": EPOCHS, "final_train_loss": train_loss}
        with open(RESULTS_DIR / "all_training.json", "w") as f:
            json.dump(result, f, indent=2)
        print(f"All folds done. Final train loss: {train_loss:.4f}")
        return result

    with open(RESULTS_DIR / f"fold_{fold}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    result = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "val_metrics": best_metrics,
    }
    with open(RESULTS_DIR / f"fold_{fold}_validation.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"Fold {fold} done. Best epoch: {best_epoch + 1}, val loss: {best_loss:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fold", default=None, help="fold number 0-4, or 'all' for all training folds"
    )
    args = parser.parse_args()

    if args.fold is None:
        folds = list(range(5))
    elif args.fold == "all":
        folds = ["all"]
    else:
        folds = [int(args.fold)]

    results = []
    for fold in folds:
        results.append(train_fold(fold))

    if len(results) > 1:
        keys = ["mse", "rmse", "mae", "r2", "pearson", "spearman"]
        mean = {}
        std = {}
        for key in keys:
            values = [
                r["val_metrics"][key]
                for r in results
                if r["val_metrics"][key] is not None
            ]
            mean[key] = float(np.mean(values)) if values else None
            std[key] = float(np.std(values, ddof=1)) if len(values) > 1 else None

        summary = {"folds": folds, "mean": mean, "std": std}
        with open(RESULTS_DIR / "validation_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print("\nValidation summary (mean +/- std):")
        for key in keys:
            if mean[key] is None:
                print(f"  {key}: n/a")
            elif std[key] is None:
                print(f"  {key}: {mean[key]:.4f}")
            else:
                print(f"  {key}: {mean[key]:.4f} +/- {std[key]:.4f}")


if __name__ == "__main__":
    main()
