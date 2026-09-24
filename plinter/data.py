"""Dataset, collation and train/validation/test splitting."""
import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm


def read_fasta(path):
    """Return (ids, sequences) in file order."""
    records = list(SeqIO.parse(str(path), "fasta"))
    return [r.id for r in records], [str(r.seq) for r in records]


def _tokenize(tokenizer, texts, desc):
    encodings = []
    for text in tqdm(texts, desc=desc):
        toks = tokenizer(text, return_tensors="pt", truncation=True)
        encodings.append((toks["input_ids"].squeeze(0), toks["attention_mask"].squeeze(0)))
    return encodings


class InteractionDataset(Dataset):
    """
    Labelled protein-ligand pairs.

    interactions_csv : columns `smile_index`, `protein_index`, `label` (0/1)
    smiles_csv       : column `smiles`; row i is ligand `smile_index == i`
    proteins_fasta   : record i is protein `protein_index == i`

    All sequences are tokenized once up front.
    """

    def __init__(self, interactions_csv, smiles_csv, proteins_fasta, protein_tokenizer, ligand_tokenizer):
        self.pairs = pd.read_csv(interactions_csv)
        smiles = pd.read_csv(smiles_csv)["smiles"].tolist()
        _, proteins = read_fasta(proteins_fasta)

        self.labels = self.pairs["label"].to_numpy().astype(int)
        self.smile_idx = self.pairs["smile_index"].to_numpy()
        self.protein_idx = self.pairs["protein_index"].to_numpy()

        self.protein_encodings = _tokenize(protein_tokenizer, proteins, "Tokenizing proteins")
        self.smiles_encodings = _tokenize(ligand_tokenizer, smiles, "Tokenizing SMILES")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        s_ids, s_mask = self.smiles_encodings[self.smile_idx[idx]]
        p_ids, p_mask = self.protein_encodings[self.protein_idx[idx]]
        return s_ids, s_mask, p_ids, p_mask, torch.tensor(self.labels[idx], dtype=torch.long)


def make_collate_fn(protein_tokenizer, ligand_tokenizer):
    def collate(batch):
        s_ids, s_mask, p_ids, p_mask, labels = zip(*batch)
        return (
            pad_sequence(s_ids, batch_first=True, padding_value=ligand_tokenizer.pad_token_id),
            pad_sequence(s_mask, batch_first=True, padding_value=0),
            pad_sequence(p_ids, batch_first=True, padding_value=protein_tokenizer.pad_token_id),
            pad_sequence(p_mask, batch_first=True, padding_value=0),
            torch.stack(labels),
        )

    return collate


def split_indices(labels, mode: str, run: int, n_runs: int, seed: int):
    """Stratified 80/10/10 train/validation/test split for one run.

    mode="kfold":  run k uses fold k of a StratifiedKFold(n_runs) as its 20% hold-out,
                   so every pair is in exactly one test set.
    mode="random": independent random stratified split with seed `seed + run`.

    The hold-out is split 50/50 into validation (early stopping) and test (reported metrics).
    """
    idx = np.arange(len(labels))
    if mode == "kfold":
        skf = StratifiedKFold(n_splits=n_runs, shuffle=True, random_state=seed)
        train_idx, holdout_idx = list(skf.split(idx, labels))[run]
        split_seed = seed
    elif mode == "random":
        split_seed = seed + run
        train_idx, holdout_idx = train_test_split(
            idx, test_size=0.2, stratify=labels, random_state=split_seed
        )
    else:
        raise ValueError(f"Unknown split mode '{mode}' (use 'kfold' or 'random').")

    val_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.5, stratify=labels[holdout_idx], random_state=split_seed
    )
    return train_idx, val_idx, test_idx


def make_loaders(dataset, train_idx, val_idx, test_idx, batch_size, collate_fn, num_workers=0):
    def loader(indices, shuffle):
        return DataLoader(
            Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle,
            collate_fn=collate_fn, num_workers=num_workers,
        )

    return loader(train_idx, True), loader(val_idx, False), loader(test_idx, False)
