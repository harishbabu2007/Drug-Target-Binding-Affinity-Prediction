import pandas as pd
import torch
import torch_geometric
from torch_geometric.data import Dataset
import numpy as np 
import os
from tqdm import tqdm
import deepchem as dc
from rdkit import Chem 
import esm 
import gc 

print(f"Torch version: {torch.__version__}")
print(f"Cuda available: {torch.cuda.is_available()}")
print(f"Torch geometric version: {torch_geometric.__version__}")

MAX_PROTEIN_SEQ_SIZE = 1022

class ProteinLigandDataset(Dataset):
    def __init__(self, root, filename, test=False, transform=None, pre_transform=None):
        """
        root = Where the dataset should be stored. This folder is split
        into raw_dir (downloaded dataset) and processed_dir (processed data). 
        """
        self.test = test
        self.filename = filename
        super(ProteinLigandDataset, self).__init__(root, transform, pre_transform)
        
    @property
    def raw_file_names(self):
        """ If this file exists in raw_dir, the download is not triggered.
            (The download func. is not implemented here)  
        """
        return self.filename

    @property
    def processed_file_names(self):
        """ If these files are found in raw_dir, processing is skipped"""
        self.data = pd.read_csv(self.raw_paths[0]).reset_index()

        if self.test:
            return [f'data_test_{i}.pt' for i in list(self.data.index)]
        else:
            return [f'data_{i}.pt' for i in list(self.data.index)]
        

    def download(self):
        pass

    def process(self):
        self.data = pd.read_csv(self.raw_paths[0]).reset_index()

        featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

        print("Loading ESM-2 model for preprocessing...")
        # model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        # model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        batch_converter = alphabet.get_batch_converter()
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # device = torch.device('cpu')
        model = model.to(device)
        print(f"ESM model loaded on {device}")

        skipped_row_count = 0
        for index, row in tqdm(self.data.iterrows(), total=self.data.shape[0]):
            # Featurize molecule
            mol = Chem.MolFromSmiles(row["smiles"])

            if mol is None:
                print("[Warning] Row Skipped")
                skipped_row_count += 1
                continue

            f = featurizer._featurize(mol)
            data = f.to_pyg_graph()

            data.y = self._get_label(row["affinity"])
            data.smiles = row["smiles"]

            try:
                protein_sequence = row['target_seq']

                if not isinstance(protein_sequence, str):
                    print(f"\nWarning: Skipping row {index} due to invalid protein sequence (not a string).")
                    continue

                protein_sequence = protein_sequence[:MAX_PROTEIN_SEQ_SIZE]

                protein_data = [("protein", protein_sequence)]
                _, _, batch_tokens = batch_converter(protein_data)
                batch_tokens = batch_tokens.to(device)

                with torch.no_grad():
                    results = model(batch_tokens, repr_layers=[6])
                token_representations = results["representations"][6]

                sequence_representation = token_representations[0, 1 : len(protein_sequence) + 1].mean(0)

                data.protein_embedding = sequence_representation.to(device)
            except Exception as e:
                skipped_row_count += 1
                print("[Warning] Skipped row due to bad protein")
                continue

            if self.test:
                torch.save(data, 
                    os.path.join(self.processed_dir, 
                                 f'data_test_{index}.pt'))
            else:
                torch.save(data, 
                    os.path.join(self.processed_dir, 
                                 f'data_{index}.pt'))
            
            # Data cleanup
            del protein_data, batch_tokens, results, token_representations, sequence_representation
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            
                
        print("[Success] Data Saved")
        print("[Info] Rows skipped in processing: ", skipped_row_count)
            

    def _get_label(self, label):
        label = np.asarray([label])
        return torch.tensor(label, dtype=torch.float64)

    def len(self):
        return self.data.shape[0]

    def get(self, idx):
        """ - Equivalent to __getitem__ in pytorch
            - Is not needed for PyG's InMemoryDataset
        """
        if self.test:
            data = torch.load(os.path.join(self.processed_dir, 
                                 f'data_test_{idx}.pt'), weights_only=False)
        else:
            data = torch.load(os.path.join(self.processed_dir, 
                                 f'data_{idx}.pt'), weights_only=False)        
        return data