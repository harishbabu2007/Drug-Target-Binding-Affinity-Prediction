import torch
import numpy as np
from sklearn.metrics import r2_score
from tqdm import tqdm
from model import MainNetwork
from preprocessing.dataset import ProteinLigandDataset
from torch_geometric.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_model(
    model_path="saved_models/best_model.pth",
    batch_size=256,
    threshold=0.5  # for optional accuracy
):
    # Load datasets
    train_dataset = ProteinLigandDataset(
        root="data", filename="dtba_train_dataset.csv"
    )
    test_dataset = ProteinLigandDataset(
        root="data", filename="dtba_test_dataset.csv", test=True
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Load model
    model = MainNetwork(
        feature_size=train_dataset[0].x.shape[1],
        edge_dim=train_dataset[0].edge_attr.shape[1]
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    loss_fn = torch.nn.MSELoss()

    def run_eval(loader, name):
        all_preds = []
        all_targets = []
        running_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Evaluating {name}"):
                batch = batch.to(device)

                p = batch.protein_embedding.to(device)
                num_graphs = int(batch.batch.max().item()) + 1
                p = p.view(num_graphs, -1)

                preds = model(
                    batch.x.float(),
                    p.float(),
                    batch.edge_attr.float(),
                    batch.edge_index,
                    batch.batch
                )

                targets = batch.y.view(-1, 1).float()

                loss = loss_fn(preds, targets)
                running_loss += loss.item()

                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        all_preds = np.vstack(all_preds).flatten()
        all_targets = np.vstack(all_targets).flatten()

        mse = running_loss / len(loader)
        rmse = np.sqrt(mse)
        r2 = r2_score(all_targets, all_preds)

        # Optional threshold accuracy
        acc = np.mean(np.abs(all_preds - all_targets) < threshold)

        print(f"\n{name} Results:")
        print(f"  MSE  : {mse:.4f}")
        print(f"  RMSE : {rmse:.4f}")
        print(f"  R²   : {r2:.4f}")
        print(f"  Accuracy (|err|<{threshold}): {acc*100:.2f}%")

        return mse, rmse, r2, acc

    # Run evaluation
    run_eval(train_loader, "Train")
    run_eval(test_loader, "Test")


if __name__ == "__main__":
    evaluate_model()
