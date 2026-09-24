"""Train and evaluate PLinter over several train/validation/test splits.

Each run gets freshly loaded encoders (so no fine-tuned weights leak between runs),
trains with early stopping on the validation split and reports metrics on the test split.

    python scripts/train.py --config configs/esmc.yaml
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml

from plinter.data import InteractionDataset, make_collate_fn, make_loaders, split_indices
from plinter.metrics import compute_metrics, format_metrics
from plinter.model import build_model, load_weights
from plinter.trainer import Trainer
from plinter.utils import enable_determinism, get_device, load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config file")
    p.add_argument("--out-dir", default="runs", help="Parent directory for run outputs")
    p.add_argument("--runs", type=int, help="Only execute these many runs (e.g. 1 for a quick check)")
    p.add_argument("--device", help="cuda | cpu (default: auto)")
    return p.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    ev = config["evaluation"]
    device = get_device(args.device)
    if ev.get("deterministic", False):
        enable_determinism()

    run_dir = Path(args.out_dir) / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print(f"Outputs: {run_dir}")

    n_runs = ev["n_runs"]
    dataset, collate_fn, records = None, None, []

    for run in range(args.runs or n_runs):
        print(f"\n=== Run {run + 1}/{n_runs} ({ev['split']} split) ===")
        set_seed(ev["seed"] + run)

        # Fresh encoders + LoRA adapters for every run
        model, protein_tok, ligand_tok = build_model(config, device=device)
        if dataset is None:
            d = config["data"]
            dataset = InteractionDataset(d["interactions"], d["smiles"], d["proteins"], protein_tok, ligand_tok)
            collate_fn = make_collate_fn(protein_tok, ligand_tok)
            pos = dataset.labels.mean()
            print(f"{len(dataset)} pairs, {pos:.1%} positive (neg/pos ratio {(1 - pos) / pos:.1f})")

        train_idx, val_idx, test_idx = split_indices(dataset.labels, ev["split"], run, n_runs, ev["seed"])
        train_loader, val_loader, test_loader = make_loaders(
            dataset, train_idx, val_idx, test_idx, config["training"]["batch_size"], collate_fn
        )

        ckpt_path = run_dir / f"run_{run}" / "best_model.pt"
        ckpt_path.parent.mkdir(exist_ok=True)
        trainer = Trainer(model, config, device, steps_per_epoch=len(train_loader))
        history = trainer.fit(train_loader, val_loader, ckpt_path)
        pd.DataFrame(history).to_csv(ckpt_path.parent / "history.csv", index=False)

        # Evaluate the best (early-stopped) weights on the held-out test split
        load_weights(model, torch.load(ckpt_path, map_location="cpu")["state_dict"])
        _, labels, logits = trainer.evaluate(test_loader)
        metrics = compute_metrics(labels, logits)
        print(f"Test: {format_metrics(metrics)}")

        pd.DataFrame({
            "pair_index": test_idx, "label": labels, "probability": torch.sigmoid(torch.from_numpy(logits)).numpy(),
        }).to_csv(ckpt_path.parent / "test_predictions.csv", index=False)
        records.append({"run": run, **metrics})

        del model, trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df.to_csv(run_dir / "metrics_per_run.csv", index=False)
    summary = {k: {"mean": df[k].mean(), "std": df[k].std()} for k in df.columns if k != "run"}
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Summary over {len(df)} runs ===")
    for k, v in summary.items():
        print(f"{k:>18}: {v['mean']:.4f} ± {v['std']:.4f}")


if __name__ == "__main__":
    main()
