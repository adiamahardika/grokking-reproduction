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

# p=113 at 30% training data is the configuration Nanda et al. (arXiv:2301.05217 §3) and Omnigrok
# (arXiv:2210.01117 §5.1) both report grokking for on modular ADDITION — the operation this repo
# trains. The earlier grid used p=97 at 50%, which is Power et al.'s Figure 1 setting for modular
# DIVISION; addition is commutative and markedly easier, and at 50% it generalized in ~300 steps
# with no plateau. Match the operation to the published setting, not just the modulus.
P = 113
STEPS = 40000        # Nanda's mainline horizon; generalization there lands around 10k.
LAYERS = 1           # Nanda uses a 1-layer transformer for this task.

# One config per question. `initScale` is the Omnigrok lever (larger init -> longer delay); the
# sweep exists because a grid that shows no grokking at any init scale is a much more informative
# negative than a single run that shows none.
GRID = [
    {"id": "canonical",      "weightDecay": 1.0, "trainFraction": 0.3, "seed": 0, "initScale": 1.0},
    {"id": "canonical-s1",   "weightDecay": 1.0, "trainFraction": 0.3, "seed": 1, "initScale": 1.0},
    {"id": "wd0",            "weightDecay": 0.0, "trainFraction": 0.3, "seed": 0, "initScale": 1.0},
    {"id": "init3",          "weightDecay": 1.0, "trainFraction": 0.3, "seed": 0, "initScale": 3.0},
    {"id": "init8",          "weightDecay": 1.0, "trainFraction": 0.3, "seed": 0, "initScale": 8.0},
    {"id": "frac0.2",        "weightDecay": 1.0, "trainFraction": 0.2, "seed": 0, "initScale": 1.0},
    {"id": "frac0.5",        "weightDecay": 1.0, "trainFraction": 0.5, "seed": 0, "initScale": 1.0},
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cpu":
        print("WARNING: CPU. This grid is hours per run — use a Colab T4 (minutes).")
    runs = []
    for cfg in GRID:
        print(f"\n=== {cfg['id']} ===")
        hist = run_training(weight_decay=cfg["weightDecay"],
                            train_fraction=cfg["trainFraction"],
                            init_scale=cfg["initScale"],
                            p=P, steps=STEPS, n_layers=LAYERS,
                            seed=cfg["seed"], split_seed=0, device=device)
        runs.append({**cfg, "history": hist})

    meta = {
        "paper": "arXiv:2201.02177", "task": "(a + b) mod p", "p": P,
        "dModel": 128, "heads": 4, "layers": LAYERS, "contextLen": 4,
        "optimizer": "AdamW", "lr": 0.001, "batch": "full", "steps": STEPS,
        "warmupSteps": 10, "weightDecayOnMatricesOnly": True,
        "chance": round(1.0 / P, 4),
        "note": "Precomputed real training runs. Not trained live in the browser.",
    }
    build_runs_json(runs, meta, out_path="grokkingRuns.json")
    # Print the table that decides whether the phenomenon actually appeared, so a run that did not
    # grok is obvious at the terminal instead of only in the plot.
    print(f"\n{'run':<14}{'memStep':>9}{'grokStep':>10}{'delay':>8}{'testFloor(xChance)':>20}")
    for r in _load(out_path="grokkingRuns.json"):
        print(f"{r['id']:<14}{str(r['memStep']):>9}{str(r['grokStep']):>10}"
              f"{str(r['delayRatio']):>8}{str(r['testFloorXChance']):>20}")
    print("\nGrokking needs delay >> 1 AND testFloor near 1x chance. "
          "Near-1 delay or a floor far above chance means ordinary learning.")


def _load(out_path):
    import json
    with open(out_path) as f:
        return json.load(f)["runs"]


if __name__ == "__main__":
    main()
