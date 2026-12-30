# Example:
# python predict.py --smiles "CCO" --sequence "MKTAYIAKQRQISFVKSHFS" --fold 0
# Use --fold all for the model trained on all training folds.

import argparse

import torch
from torch_geometric.data import Batch, Data

from featurizer import smiles_to_graph
from make_protein_embeddings import embed_sequence, load_esm
from model import MainNetwork, predict_batch
from settings import CHECKPOINT_DIR, EDGE_DIM, FEATURE_SIZE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smiles", required=True, help="drug SMILES string")
    parser.add_argument("--sequence", required=True, help="protein sequence")
    parser.add_argument(
        "--fold", default="0", help="fold number 0-4, or 'all' for the full model"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graph = smiles_to_graph(args.smiles)

    esm_model, batch_converter, esm_device = load_esm()
    embedding = embed_sequence(
        args.sequence, esm_model, batch_converter, esm_device
    )

    data = Data(
        x=graph["x"],
        edge_index=graph["edge_index"],
        edge_attr=graph["edge_attr"],
        protein_embedding=embedding,
        y=torch.zeros(1),
        interaction_id=torch.zeros(1, dtype=torch.long),
    )
    batch = Batch.from_data_list([data]).to(device)

    if args.fold == "all":
        checkpoint_file = CHECKPOINT_DIR / "all" / "model.pt"
    else:
        checkpoint_file = CHECKPOINT_DIR / f"fold_{args.fold}" / "best.pt"
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)

    model = MainNetwork(FEATURE_SIZE, EDGE_DIM).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        score = predict_batch(model, batch).item()

    print(f"Predicted KIBA score: {score:.4f}")


if __name__ == "__main__":
    main()
