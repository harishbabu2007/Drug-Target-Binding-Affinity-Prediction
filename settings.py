from pathlib import Path

ROOT = Path(__file__).resolve().parent

# data folders
RAW_DIR = ROOT / "data" / "raw" / "kiba"
PROCESSED_DIR = ROOT / "data" / "processed"
INTERACTIONS_FILE = PROCESSED_DIR / "kiba_interactions.csv"
SPLITS_FILE = PROCESSED_DIR / "kiba_splits.json"
GRAPH_DIR = PROCESSED_DIR / "ligand_graphs"
EMBEDDING_DIR = PROCESSED_DIR / "protein_embeddings"

# output folders
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# KIBA download location (fixed to one commit of DeepDTA)
COMMIT = "a546a8433a6822e958f36171c4356ad6f414d623"
KIBA_URL = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/" + COMMIT + "/data/kiba"

# feature sizes
FEATURE_SIZE = 30       # number of atom features
EDGE_DIM = 11           # number of bond features
PROTEIN_DIM = 320       # ESM-2 embedding size
MAX_SEQ_LEN = 1022      # ESM-2 limit
REPR_LAYER = 6          # layer used from ESM-2

# training settings
SEED = 42
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE = 15           # early stopping patience
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
