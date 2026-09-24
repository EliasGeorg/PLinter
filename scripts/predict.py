"""Predict interaction probabilities with a trained PLinter model.

Two input modes:

  # 1) specific pairs from a CSV (columns: sequence, smiles; optional protein_id, smiles_id)
  python scripts/predict.py --checkpoint runs/<run>/run_0/best_model.pt --pairs pairs.csv --out preds.csv

  # 2) every protein x every ligand
  python scripts/predict.py --checkpoint ... --fasta proteins.fasta --smiles smiles.csv --out preds.csv

Each unique protein and ligand is encoded once; only the cross-attention head runs per pair.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from plinter.data import read_fasta
from plinter.model import load_checkpoint
from plinter.utils import get_device, load_config


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", help="Only needed for legacy checkpoints without a stored config")
    p.add_argument("--pairs", help="CSV with one protein-ligand pair per row")
    p.add_argument("--seq-col", default="sequence")
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--fasta", help="Protein FASTA (all-pairs mode)")
    p.add_argument("--smiles", help="Ligand CSV (all-pairs mode)")
    p.add_argument("--smiles-id-col", help="Ligand ID column in --smiles CSV (all-pairs mode)")
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device")
    return p.parse_args()


def load_inputs(args):
    """Returns (pairs dataframe with protein_idx/smiles_idx columns, unique sequences, unique smiles)."""
    if args.pairs:
        df = pd.read_csv(args.pairs)
        for col in (args.seq_col, args.smiles_col):
            if col not in df.columns:
                raise ValueError(f"--pairs CSV is missing column '{col}'")
        sequences = df[args.seq_col].drop_duplicates().tolist()
        smiles = df[args.smiles_col].drop_duplicates().tolist()
        df["protein_idx"] = df[args.seq_col].map({s: i for i, s in enumerate(sequences)})
        df["smiles_idx"] = df[args.smiles_col].map({s: i for i, s in enumerate(smiles)})
        return df, sequences, smiles

    if not (args.fasta and args.smiles):
        raise ValueError("Give either --pairs, or both --fasta and --smiles.")
    protein_ids, sequences = read_fasta(args.fasta)
    lig = pd.read_csv(args.smiles)
    smiles = lig["smiles"].tolist()
    smiles_ids = lig[args.smiles_id_col].tolist() if args.smiles_id_col else list(range(len(smiles)))

    p_idx, s_idx = np.meshgrid(np.arange(len(sequences)), np.arange(len(smiles)), indexing="ij")
    df = pd.DataFrame({"protein_idx": p_idx.ravel(), "smiles_idx": s_idx.ravel()})
    df.insert(0, "protein_id", np.asarray(protein_ids)[df.protein_idx])
    df.insert(1, "smiles_id", np.asarray(smiles_ids)[df.smiles_idx])
    df.insert(2, "smiles", np.asarray(smiles)[df.smiles_idx])
    return df, sequences, smiles


@torch.no_grad()
def encode_all(encode_fn, tokenizer, texts, device, batch_size=32, desc=""):
    """Encode texts in batches; returns a list of per-sequence embeddings without padding."""
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        toks = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True)
        ids, mask = toks["input_ids"].to(device), toks["attention_mask"].to(device)
        emb = encode_fn(ids, mask).float().cpu()
        for e, m in zip(emb, mask.cpu()):
            out.append(e[: int(m.sum())])
    return out


@torch.no_grad()
def predict_pairs(model, df, prot_embs, lig_embs, device, batch_size):
    def batch_of(embs, idx):
        seqs = [embs[i] for i in idx]
        masks = [torch.ones(len(s), dtype=torch.long) for s in seqs]
        return (pad_sequence(seqs, batch_first=True).to(device),
                pad_sequence(masks, batch_first=True).to(device))

    p_all, s_all = df["protein_idx"].to_numpy(), df["smiles_idx"].to_numpy()
    probs = []
    for i in tqdm(range(0, len(df), batch_size), desc="Predicting"):
        p_emb, p_mask = batch_of(prot_embs, p_all[i:i + batch_size])
        s_emb, s_mask = batch_of(lig_embs, s_all[i:i + batch_size])
        logits = model.interact(s_emb, s_mask, p_emb, p_mask)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def main():
    args = parse_args()
    device = get_device(args.device)
    config = load_config(args.config) if args.config else None
    model, protein_tok, ligand_tok, _ = load_checkpoint(args.checkpoint, device=device, config=config)

    df, sequences, smiles = load_inputs(args)
    print(f"{len(df)} pairs: {len(sequences)} proteins x {len(smiles)} ligands")

    prot_embs = encode_all(model.encode_protein, protein_tok, sequences, device, desc="Encoding proteins")
    lig_embs = encode_all(model.encode_ligand, ligand_tok, smiles, device, desc="Encoding ligands")

    df["probability"] = predict_pairs(model, df, prot_embs, lig_embs, device, args.batch_size)
    df["prediction"] = (df["probability"] >= args.threshold).astype(int)
    df.drop(columns=["protein_idx", "smiles_idx"]).to_csv(args.out, index=False)
    print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()
