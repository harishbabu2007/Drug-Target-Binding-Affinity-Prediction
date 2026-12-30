# Save one ESM-2 embedding per unique protein in the KIBA dataset.
# The model is frozen and we use the mean of layer 6 outputs.
import pandas as pd
import torch
import esm

from settings import EMBEDDING_DIR, INTERACTIONS_FILE, MAX_SEQ_LEN, REPR_LAYER


def load_esm():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    model = model.to(device)
    batch_converter = alphabet.get_batch_converter()
    return model, batch_converter, device


def embed_sequence(sequence, model, batch_converter, device):
    sequence = sequence[:MAX_SEQ_LEN]
    data = [("protein", sequence)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)

    with torch.no_grad():
        output = model(tokens, repr_layers=[REPR_LAYER])

    # Skip the BOS token (index 0) and the EOS token after the sequence.
    representations = output["representations"][REPR_LAYER]
    embedding = representations[0, 1 : len(sequence) + 1].mean(dim=0)
    return embedding.cpu().float()


def make_protein_embeddings():
    df = pd.read_csv(INTERACTIONS_FILE, usecols=["protein_id", "target_seq"], dtype=str)
    proteins = df.drop_duplicates("protein_id")

    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

    missing = []
    skipped = 0
    for protein_id, sequence in zip(proteins["protein_id"], proteins["target_seq"]):
        path = EMBEDDING_DIR / f"{protein_id}.pt"
        if path.exists():
            skipped += 1
        else:
            missing.append((protein_id, sequence))

    if missing:
        print("Loading ESM-2 model...")
        model, batch_converter, device = load_esm()

        for i, (protein_id, sequence) in enumerate(missing, start=1):
            embedding = embed_sequence(sequence, model, batch_converter, device)
            payload = {
                "protein_id": protein_id,
                "sequence": sequence,
                "embedding": embedding,
            }
            torch.save(payload, EMBEDDING_DIR / f"{protein_id}.pt")
            if i % 20 == 0:
                print("Saved", i, "of", len(missing), "embeddings")

    print(
        f"Protein embeddings ready: made {len(missing)}, already had {skipped}, "
        f"total {len(proteins)}"
    )


if __name__ == "__main__":
    make_protein_embeddings()
