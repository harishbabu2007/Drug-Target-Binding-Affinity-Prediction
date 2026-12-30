import ast
import csv
import json
import pickle

import numpy as np

from settings import INTERACTIONS_FILE, RAW_DIR, SPLITS_FILE


def prepare():
    with open(RAW_DIR / "Y", "rb") as f:
        Y = pickle.load(f, encoding="latin1")

    with open(RAW_DIR / "ligands_can.txt") as f:
        ligands = json.load(f)
        
    with open(RAW_DIR / "proteins.txt") as f:
        proteins = json.load(f)

    train_folds = ast.literal_eval((RAW_DIR / "folds" / "train_fold_setting1.txt").read_text())
    test_fold = ast.literal_eval((RAW_DIR / "folds" / "test_fold_setting1.txt").read_text())

    if Y.shape != (len(ligands), len(proteins)):
        raise ValueError("Y shape does not match ligands/proteins files")

    # One interaction for every non-NaN entry
    rows, cols = np.where(~np.isnan(Y))

    all_fold_ids = [ids for fold in train_folds for ids in fold] + list(test_fold)

    if sorted(all_fold_ids) != list(range(len(rows))):
        raise ValueError("Fold indices do not match the measured interactions")

    drug_ids = list(ligands.keys())
    protein_ids = list(proteins.keys())

    INTERACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(INTERACTIONS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["interaction_id", "drug_id", "protein_id", "smiles", "target_seq", "kiba_score"])

        for i in range(len(rows)):
            r = int(rows[i])
            c = int(cols[i])

            drug_id = drug_ids[r]
            protein_id = protein_ids[c]

            writer.writerow(
                [
                    i,
                    drug_id,
                    protein_id,
                    ligands[drug_id],
                    proteins[protein_id],
                    repr(float(Y[r, c])),
                ]
            )

    splits = {
        "train_folds": train_folds,
        "test_fold": test_fold,
        "num_interactions": len(rows),
    }
    
    with open(SPLITS_FILE, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print("Saved interactions:", INTERACTIONS_FILE)
    print("Number of interactions:", len(rows))
    print("Number of compounds:", len(ligands))
    print("Number of proteins:", len(proteins))
    print("Saved splits:", SPLITS_FILE)


if __name__ == "__main__":
    prepare()
