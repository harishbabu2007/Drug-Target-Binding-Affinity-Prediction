import pandas as pd
import os
from sklearn.model_selection import train_test_split
from rdkit import Chem
import esm
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
parent_dir= os.path.join(BASE_DIR, "..")
os.path.normpath(parent_dir)


NUM_ENTRIES = 40000
MAX_PROTEIN_SEQ_SIZE = 1022


model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device('cpu')
model = model.to(device)
print(f"ESM model loaded on {device}")


try:
    df = pd.read_csv(os.path.join(parent_dir,"data/raw/Ki_bind.tsv"), sep='\t')
    df = df[:NUM_ENTRIES]
    df = df[['smiles', 'target_seq', 'affinity']]

    
    def is_valid_smiles(smiles) -> bool:
        return Chem.MolFromSmiles((smiles)) is not None
    
    def is_valid_protien(protein_sequence) -> bool:
        protein_sequence = protein_sequence[:MAX_PROTEIN_SEQ_SIZE]

        try:
            protein_data = [("protein", protein_sequence)]
            _, _, batch_tokens = batch_converter(protein_data)
            batch_tokens = batch_tokens.to(device)

            with torch.no_grad():
                results = model(batch_tokens, repr_layers=[6])
            token_representations = results["representations"][6]

            sequence_representation = token_representations[0, 1 : len(protein_sequence) + 1].mean(0)

            protein_embedding = sequence_representation.to(device)

            return True
        except Exception as e:
            return False
    
    mask = df['smiles'].apply(lambda x: is_valid_smiles(x) if isinstance(x, str) else False)
    df = df[mask]

    mask2 = df['target_seq'].apply(lambda x: is_valid_protien(x) if isinstance(x, str) else False)
    df = df[mask2]

    # print(df)

    x = df[['target_seq', 'smiles']]
    y = df['affinity']

    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.1)

    df_train = pd.concat([x_train, y_train], axis=1)
    df_test = pd.concat([x_test, y_test], axis=1)

    print(df_train.head())
    print(df_test.head())

    df_train.to_csv(os.path.join(parent_dir, "data/raw/dtba_train_dataset.csv"), index=False)
    print("[Success] Training Data Saved Successfully")
    df_test.to_csv(os.path.join(parent_dir, "data/raw/dtba_test_dataset.csv"), index=False)
    print("[Success] Testing Data Saved Successfully")

    print(f"rows_train: {len(df_train)}")
    print(f"rows_test: {len(df_test)}")

except Exception as e:
    print(e)
    print("[Error] Data saving failed")