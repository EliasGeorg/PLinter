# PLinter

**P**rotein–**L**igand **inter**action prediction. Given a protein sequence and a ligand SMILES, PLinter predicts the probability that they interact. It was developed for olfactory receptor–odorant pairs.

## Model

```
protein sequence ──► ESM-C (LoRA) ──► per-residue embeddings ──► linear projection ─┐
                                                                                   ├─► cross-attention ligand→protein ─► attentive pooling ─┐
ligand SMILES ────► MoLFormer (LoRA) ─► per-token embeddings ──────────────────────┤                                                        ├─► concat ─► MLP ─► P(interaction)
                                                                                   └─► cross-attention protein→ligand ─► attentive pooling ─┘
```

- **Encoders:** [ESM-C](https://github.com/evolutionaryscale/esm) (`esmc_300m`) for proteins and [MoLFormer-XL](https://huggingface.co/ibm/MoLFormer-XL-both-10pct) for ligands. Both are fine-tuned end-to-end through LoRA adapters; the pretrained weights stay frozen.
- **Interaction head:** two multi-head cross-attention blocks, one per direction, each followed by attentive pooling and then a 2-layer MLP classifier.
- **Class imbalance:** positives are rare, so the loss is binary cross-entropy with a positive-class weight (`pos_weight`).
- **Model selection:** early stopping on a validation split using `λ·ROC-AUC + (1−λ)·HM`, where HM is the harmonic mean of the two per-class accuracies.

## Installation

```bash
git clone <repo-url> && cd PLinter
pip install -r requirements.txt
pip install -e .
```

A CUDA GPU is strongly recommended. The pretrained encoders are downloaded automatically on first use.

## Data format

Paths are set in the config (`data:` section).

| File | Content |
|---|---|
| interactions CSV | `smile_index`, `protein_index`, `label` (1 = interacts, 0 = does not) |
| SMILES CSV | column `smiles`; row *i* is ligand `smile_index = i` |
| protein FASTA | record *i* is protein `protein_index = i` |

## Training and evaluation

```bash
python scripts/train.py --config configs/esmc.yaml
```

The script trains `n_runs` models on stratified 80/10/10 train/validation/test splits (`split: random` or `split: kfold`) and reports test metrics as mean ± std. Encoders are reloaded from their pretrained weights for every run. Outputs go to `runs/run_<timestamp>/`:

```
config.yaml            # config used
metrics_per_run.csv    # test metrics of every run
summary.json           # mean ± std
run_<k>/best_model.pt  # LoRA adapters + head (the frozen pretrained weights are not stored)
run_<k>/history.csv    # per-epoch training/validation log
run_<k>/test_predictions.csv
```

Use `--runs 1` for a quick single-run check.

## Prediction

```bash
# specific pairs: CSV with columns `sequence`, `smiles` (other columns are kept in the output)
python scripts/predict.py --checkpoint runs/<run>/run_0/best_model.pt --pairs pairs.csv --out predictions.csv

# every protein × every ligand
python scripts/predict.py --checkpoint runs/<run>/run_0/best_model.pt \
    --fasta proteins.fasta --smiles ligands.csv --out predictions.csv
```

Each unique protein and ligand is encoded only once, so large screens stay fast.

## Results



## Citation

> _Placeholder — citation will be added upon publication._

## License

[MIT](LICENSE)
