# Drug Target Binding Affinity Prediction

This repository contains a small PyTorch model that predicts how strongly a
drug binds to a protein. The model takes a drug SMILES string and a protein
amino acid sequence and outputs one number, the predicted KIBA binding affinity
score.

The code is split into small scripts so each part of the pipeline can be read
and run on its own. The model architecture and the KIBA data preparation match
the original DTBA project.

## How it works

The model has two input branches.

The drug branch turns the SMILES string into a molecular graph using RDKit. Each
atom is described by 30 features and each bond by 11 features. Every bond is
stored in both directions. The graph goes through two `TransformerConv` layers
from PyTorch Geometric, followed by a small MLP. The atom representations are
pooled with both mean pooling and max pooling and then combined.

The protein branch uses a frozen ESM-2 model (`esm2_t6_8M_UR50D`). Sequences are
cut to 1022 residues, which is the model limit. The representation from layer 6
is averaged over the residue tokens, excluding the start and end tokens. This
gives a 320 number vector for each protein. ESM-2 weights are not updated during
training.

The ligand vector and protein vector are joined and passed through a final MLP
that outputs one predicted KIBA score. The full model is in `model.py`.

## Dataset and folds

The project uses the KIBA dataset from the DeepDTA repository. The download URL
is pinned to a specific commit in `settings.py`.

The raw files contain:

- `Y`: a matrix of 2111 drugs by 229 proteins with binding scores. Missing
  entries are stored as NaN.
- `ligands_can.txt`: a JSON dictionary of drug IDs to SMILES strings.
- `proteins.txt`: a JSON dictionary of protein IDs to amino acid sequences.
- `folds/train_fold_setting1.txt`: five predefined training/validation folds.
- `folds/test_fold_setting1.txt`: the fixed test fold.

There are 118,254 measured interactions in the matrix. The five training folds
have 19,709 interactions each, so 98,545 interactions are available for
training and validation. The fixed test fold has 19,709 interactions.

`prepare_kiba.py` turns the raw matrix into one CSV file with columns
`interaction_id`, `drug_id`, `protein_id`, `smiles`, `target_seq`, and
`kiba_score`. It also writes a JSON file with the fold indices.

## Files

- `settings.py`: paths, model sizes, and training hyperparameters.
- `download_kiba.py`: downloads the five raw KIBA files.
- `prepare_kiba.py`: builds the interactions CSV and splits JSON.
- `featurizer.py`: converts a SMILES string into a molecular graph.
- `make_drug_graphs.py`: saves one graph for each unique drug.
- `make_protein_embeddings.py`: saves one ESM-2 embedding for each protein.
- `data.py`: PyTorch dataset that reads the saved graphs and embeddings.
- `model.py`: the `MainNetwork` model and the batch prediction helper.
- `metrics.py`: MSE, RMSE, MAE, R2, Pearson, and Spearman metrics.
- `train.py`: training loop for cross validation or all training folds.
- `evaluate.py`: evaluates a checkpoint on the fixed test fold.
- `predict.py`: predicts a score for one custom drug and protein pair.

## Requirements

Python 3.10 or newer is recommended. Install the dependencies with:

```bash
pip install -r requirements.txt
```

The main packages are PyTorch, PyTorch Geometric, RDKit, and `fair-esm`. A CUDA
GPU is not required, but training on CPU is much slower. The ESM-2 weights are
downloaded automatically on the first run and cached by PyTorch.

## Step 1: Prepare the data

Run these four scripts before training. Each script skips files that already
exist, so it is safe to run them again after an interruption.

```bash
python download_kiba.py
python prepare_kiba.py
python make_drug_graphs.py
python make_protein_embeddings.py
```

What each script does:

- `download_kiba.py` downloads the raw files to `data/raw/kiba/`.
- `prepare_kiba.py` creates `data/processed/kiba_interactions.csv` and
  `data/processed/kiba_splits.json`.
- `make_drug_graphs.py` creates one `.pt` file per drug in
  `data/processed/ligand_graphs/`.
- `make_protein_embeddings.py` creates one `.pt` file per protein in
  `data/processed/protein_embeddings/`.

The cached graph files and protein embeddings are reused by the dataset during
training, evaluation, and prediction.

## Step 2: Train

Train all five cross validation folds:

```bash
python train.py
```

Train a single fold:

```bash
python train.py --fold 0
```

For each fold, four of the five training folds are used for training and the
remaining fold is used for validation. The test fold is never used during
training. Training uses AdamW, `ReduceLROnPlateau`, and early stopping. The
checkpoint with the best validation loss is saved to
`checkpoints/fold_0/best.pt` (or the matching fold folder). Training history
and validation metrics are written to `results/`.

To train one model on all five training folds without cross validation:

```bash
python train.py --fold all
```

This uses all 98,545 training interactions. Since there is no validation split
in this mode, training runs for the fixed number of epochs in `settings.py`
and does not use early stopping. The model from the last epoch is saved to
`checkpoints/all/model.pt`.

Running all five cross validation folds can take several hours depending on the
GPU. For a quick check, run one fold first.

## Step 3: Evaluate on the test fold

Evaluate a cross validation fold checkpoint:

```bash
python evaluate.py --fold 0
```

Evaluate the model trained on all training folds:

```bash
python evaluate.py --fold all
```

The script loads the matching checkpoint, predicts all 19,709 test
interactions, prints the metrics, and saves:

- `results/fold_0_test_metrics.json` or `results/all_test_metrics.json`
- `results/fold_0_test_predictions.csv` or `results/all_test_predictions.csv`

The metrics are MSE, RMSE, MAE, R2, Pearson correlation, and Spearman
correlation. The predictions CSV contains the interaction ID, drug ID, protein
ID, actual score, predicted score, and residual.

## Results

The all-folds model was trained for 100 epochs on 98,545 training
interactions. Final training loss was 0.5206. Evaluation on the fixed test fold
used 19,709 interactions and produced these results:

| Metric | Value |
|---|---:|
| MSE | 0.5594 |
| RMSE | 0.7479 |
| MAE | 0.4788 |
| R2 | 0.1769 |
| Pearson | 0.5018 |
| Spearman | 0.5179 |

The rank correlations are around 0.50, so the model does a reasonable job of
ordering interactions. The R2 is modest because predictions are compressed
toward the mean. Actual test scores range from 6.1 to 16.1 with standard
deviation 0.824, while predictions range from 9.86 to 15.27 with standard
deviation 0.387. The model predicts the middle of the distribution well but
misses the extreme scores.

The saved files for this run are `results/all_training.json`,
`results/all_test_metrics.json`, and `results/all_test_predictions.csv`. The
checkpoint is `checkpoints/all/model.pt`.

Five-fold cross validation has not been run yet, so there are no fold-by-fold
validation results in the repository at the moment.

## Step 4: Predict one drug and protein pair

```bash
python predict.py --smiles "CCO" --sequence "MKTAYIAKQRQISFVKSHFS" --fold 0
```

To use the model trained on all training folds:

```bash
python predict.py --smiles "CCO" --sequence "MKTAYIAKQRQISFVKSHFS" --fold all
```

The script converts the SMILES string to a graph, runs the protein sequence
through ESM-2, loads the chosen checkpoint, and prints one predicted KIBA
score.

## Configuration

All main settings live in `settings.py`. The important ones are:

- `BATCH_SIZE`: training batch size, default 32.
- `EVAL_BATCH_SIZE`: evaluation batch size, default 64.
- `EPOCHS`: maximum training epochs, default 100.
- `LEARNING_RATE`: AdamW learning rate, default `1e-4`.
- `WEIGHT_DECAY`: AdamW weight decay, default `1e-5`.
- `PATIENCE`: early stopping patience, default 15.
- `SCHEDULER_PATIENCE`: learning rate scheduler patience, default 5.
- `SEED`: random seed, default 42.

Change these values in `settings.py` before running `train.py` if you want a
different training setup.

## Directory layout

Generated files are ignored by git.

```text
data/
  raw/kiba/                 downloaded KIBA files
  processed/
    kiba_interactions.csv
    kiba_splits.json
    ligand_graphs/
    protein_embeddings/
checkpoints/
  fold_0/best.pt            cross validation checkpoints
  all/model.pt              full training checkpoint
results/
  fold_0_history.json
  fold_0_validation.json
  fold_0_test_metrics.json
  fold_0_test_predictions.csv
  all_training.json
  all_test_metrics.json
  all_test_predictions.csv
```

## Notes

- The model architecture and data preprocessing are kept the same as the
  original project.
- ESM-2 is frozen. No protein model weights are trained.
- Cached graph and embedding files are large, so do not delete them unless you
  plan to regenerate them.
- The reported test results come from the single all-folds model. Run
  `python train.py` and `python evaluate.py --fold 0` through `--fold 4` to add
  five-fold cross validation results.
