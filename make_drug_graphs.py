import pandas as pd
import torch

from featurizer import smiles_to_graph
from settings import GRAPH_DIR, INTERACTIONS_FILE


def make_drug_graphs():
    df = pd.read_csv(INTERACTIONS_FILE, usecols=["drug_id", "smiles"], dtype=str)
    drugs = df.drop_duplicates("drug_id")

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    made = 0
    skipped = 0

    for drug_id, smiles in zip(drugs["drug_id"], drugs["smiles"]):
        path = GRAPH_DIR / f"{drug_id}.pt"
        if path.exists():
            skipped += 1
            continue

        graph = smiles_to_graph(smiles)
        graph["drug_id"] = drug_id
        graph["smiles"] = smiles
        torch.save(graph, path)
        made += 1

        if made % 200 == 0:
            print("Saved", made, "graphs")

    print(f"Drug graphs ready: made {made}, already had {skipped}, total {len(drugs)}")


if __name__ == "__main__":
    make_drug_graphs()
