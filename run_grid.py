"""Run the reproduction grid and export ``grokkingRuns.json``.

Grid: canonical (wd=1.0, frac=0.5) with a second seed, a weight-decay-off
ablation, and a train-fraction sweep (0.3 / 0.7). Each cell becomes one entry in
the JSON the portfolio interactive scrubs between.

For a quick smoke test, lower STEPS (e.g. 2000) — you won't see grokking, but the
pipeline and export are exercised end to end.
"""
import torch

from export_runs import build_runs_json
from train import run_training

P = 97
STEPS = 100000

GRID = [
    {"id": "wd1.0-frac0.5",    "weightDecay": 1.0, "trainFraction": 0.5, "seed": 0},
    {"id": "wd1.0-frac0.5-s1", "weightDecay": 1.0, "trainFraction": 0.5, "seed": 1},
    {"id": "wd0-frac0.5",      "weightDecay": 0.0, "trainFraction": 0.5, "seed": 0},
    {"id": "wd1.0-frac0.3",    "weightDecay": 1.0, "trainFraction": 0.3, "seed": 0},
    {"id": "wd1.0-frac0.7",    "weightDecay": 1.0, "trainFraction": 0.7, "seed": 0},
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    runs = []
    for cfg in GRID:
        print(f"\n=== {cfg['id']} ===")
        hist = run_training(weight_decay=cfg["weightDecay"],
                            train_fraction=cfg["trainFraction"],
                            p=P, steps=STEPS, seed=cfg["seed"], device=device)
        runs.append({**cfg, "history": hist})

    meta = {
        "paper": "arXiv:2201.02177", "task": "(a + b) mod p", "p": P,
        "dModel": 128, "heads": 4, "layers": 2, "contextLen": 4,
        "optimizer": "AdamW", "lr": 0.001, "batch": "full", "steps": STEPS,
        "note": "Precomputed real training runs. Not trained live in the browser.",
    }
    build_runs_json(runs, meta, out_path="grokkingRuns.json")


if __name__ == "__main__":
    main()
