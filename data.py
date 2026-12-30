import json

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from settings import EMBEDDING_DIR, GRAPH_DIR, INTERACTIONS_FILE, SPLITS_FILE


class KibaDataset(Dataset):
    def __init__(self, split, fold=0):
        df = pd.read_csv(
            INTERACTIONS_FILE,
            usecols=["interaction_id", "drug_id", "protein_id", "kiba_score"],
        )

        with open(SPLITS_FILE) as f:
            splits = json.load(f)

        if split == "train":
            ids = []
            for i, fold_ids in enumerate(splits["train_folds"]):
                # "all" uses every training fold, otherwise we leave one out for validation.
                if fold == "all" or i != fold:
                    ids.extend(fold_ids)
        elif split == "val":
            if fold == "all":
                raise ValueError("no validation split when training on all folds")
            ids = splits["train_folds"][fold]
        elif split == "test":
            ids = splits["test_fold"]
        else:
            raise ValueError("split must be train, val or test")

        df = df[df["interaction_id"].isin(ids)].sort_values("interaction_id")
        if len(df) != len(ids):
            raise RuntimeError("Some interactions from the split are missing in the csv")

        self.rows = df.to_dict("records")
        self.graphs = {}
        self.embeddings = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        drug_id = row["drug_id"]
        protein_id = row["protein_id"]

        # Load each drug/protein only once and keep it in memory.
        if drug_id not in self.graphs:
            self.graphs[drug_id] = torch.load(
                GRAPH_DIR / f"{drug_id}.pt", weights_only=True
            )

        if protein_id not in self.embeddings:
            data = torch.load(
                EMBEDDING_DIR / f"{protein_id}.pt", weights_only=True
            )
            data = data["embedding"]

            self.embeddings[protein_id] = data.float()

        graph = self.graphs[drug_id]

        return Data(
            x=graph["x"].float(),
            edge_index=graph["edge_index"].long(),
            edge_attr=graph["edge_attr"].float(),
            protein_embedding=self.embeddings[protein_id],
            y=torch.tensor([float(row["kiba_score"])], dtype=torch.float32),
            interaction_id=torch.tensor([int(row["interaction_id"])], dtype=torch.long),
        )
