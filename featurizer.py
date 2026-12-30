# Convert a SMILES string into a molecular graph.
# This follows DeepChem 2.5.0 MolGraphConvFeaturizer(use_edges=True).
# Node features have size 30 and edge features have size 11.

import os

import numpy as np
import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

ATOM_TYPES = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
HYBRIDIZATIONS = ["SP", "SP2", "SP3"]
NUM_HS = [0, 1, 2, 3, 4]
DEGREES = [0, 1, 2, 3, 4, 5]
BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
BOND_STEREO = ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"]

_feature_factory = None


def one_hot(value, choices, include_unknown):
    size = len(choices) + 1 if include_unknown else len(choices)
    result = [0.0] * size
    if value in choices:
        result[choices.index(value)] = 1.0
    elif include_unknown:
        result[-1] = 1.0
    return result


def get_hbond_info(mol):
    global _feature_factory
    if _feature_factory is None:
        config_file = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _feature_factory = ChemicalFeatures.BuildFeatureFactory(config_file)
    features = _feature_factory.GetFeaturesForMol(mol)
    return [(f.GetAtomIds()[0], f.GetFamily()) for f in features]


def get_atom_features(atom, hbond_info):
    hbond = [0.0, 0.0]
    for atom_index, family in hbond_info:
        if atom_index == atom.GetIdx():
            if family == "Donor":
                hbond[0] = 1.0
            elif family == "Acceptor":
                hbond[1] = 1.0

    values = []
    values += one_hot(atom.GetSymbol(), ATOM_TYPES, True)
    values += [float(atom.GetFormalCharge())]
    values += one_hot(str(atom.GetHybridization()), HYBRIDIZATIONS, False)
    values += hbond
    values += [float(atom.GetIsAromatic())]
    values += one_hot(atom.GetTotalDegree(), DEGREES, True)
    values += one_hot(atom.GetTotalNumHs(), NUM_HS, True)
    return np.array(values, dtype=float)


def get_bond_features(bond):
    values = []
    values += one_hot(str(bond.GetBondType()), BOND_TYPES, False)
    values += [int(bond.IsInRing())]
    values += [int(bond.GetIsConjugated())]
    values += one_hot(str(bond.GetStereo()), BOND_STEREO, True)
    return np.array(values, dtype=float)


def smiles_to_graph(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Invalid SMILES string")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not read SMILES: " + smiles)

    hbond_info = get_hbond_info(mol)
    x = np.array([get_atom_features(atom, hbond_info) for atom in mol.GetAtoms()], dtype=float)

    src = []
    dst = []
    edge_features = []

    # Every bond is stored in both directions.
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        features = get_bond_features(bond)
        src += [a, b]
        dst += [b, a]
        edge_features += [features, features]

    edge_index = np.array([src, dst], dtype=np.int64)
    if len(edge_features) == 0:
        edge_attr = np.zeros((0, 11), dtype=float)
    else:
        edge_attr = np.array(edge_features, dtype=float)

    return {
        "x": torch.tensor(x, dtype=torch.float32),
        "edge_index": torch.tensor(edge_index, dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
    }
