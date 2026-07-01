# Grokking, reproduced

A small, from-scratch reproduction of **Grokking: Generalization Beyond Overfitting
on Small Algorithmic Datasets** (Power et al., 2022 · [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)).

A 2-layer decoder-only Transformer is trained on `(a + b) mod p` (p = 97). With
enough weight decay the model first **memorizes** the training set (train accuracy
→ 100%) while test accuracy stays near chance, then — much later — suddenly
**generalizes**, with test accuracy jumping toward 100%. That delayed
generalization is "grokking."

The curves this repo produces feed the interactive demo on my portfolio
(`/research/grokking`), which scrubs between these **precomputed real runs**. No
numbers are hand-authored.

## Run it

Free Google Colab (T4) — open [`grokking.ipynb`](grokking.ipynb), set the runtime to
**GPU**, and Run all. Or locally:

```bash
pip install -r requirements.txt
python run_grid.py        # runs the grid, writes grokkingRuns.json
```

A single canonical run is ~10–60 min on a T4; the full 5-run grid is a couple of
hours. For a quick smoke test, lower `STEPS` in `run_grid.py` (you won't see
grokking, but the pipeline + export run end to end).

## What's here

| File | Purpose |
|---|---|
| `model.py` | From-scratch decoder-only Transformer. |
| `train.py` | Dataset, frozen split, full-batch AdamW loop — `run_training(...)`. |
| `run_grid.py` | The reproduction grid (weight-decay on/off + fraction sweep) → `grokkingRuns.json`. |
| `export_runs.py` | Log-spaced downsampling + JSON exporter (the contract the portfolio consumes). |
| `grokking.ipynb` | Colab notebook: run the grid, plot curves, download the JSON. |

## The grid

| id | weight decay | train fraction | why |
|---|---|---|---|
| `wd1.0-frac0.5` | 1.0 | 0.5 | canonical headline curve |
| `wd1.0-frac0.5-s1` | 1.0 | 0.5 | second seed (seed sensitivity) |
| `wd0-frac0.5` | 0.0 | 0.5 | ablation — weight decay is the lever; expect little/no grok in budget |
| `wd1.0-frac0.3` | 1.0 | 0.3 | less data → grok later |
| `wd1.0-frac0.7` | 1.0 | 0.7 | more data → grok earlier |

## Honesty

Absolute steps-to-grok depend on seed, weight decay, and data fraction and will
**not** match the paper's exact numbers — the goal is reproducing the
*phenomenon* (the phase transition) and the *trend* (more weight decay / more data
→ earlier grok). `grokStep` in the JSON is the first logged step where real
`testAcc ≥ 0.9`, or `null` if it never groks in the step budget.
