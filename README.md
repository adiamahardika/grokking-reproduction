# Grokking, reproduced

A small, from-scratch reproduction of **Grokking: Generalization Beyond Overfitting
on Small Algorithmic Datasets** (Power et al., 2022 · [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)).

A decoder-only Transformer is trained on `(a + b) mod p`. With enough weight decay
the model first **memorizes** the training set (train accuracy → 100%) while test
accuracy stays near chance, then — much later — suddenly **generalizes**, with
test accuracy jumping toward 100%. That delayed generalization is "grokking."

The curves this repo produces feed my portfolio. No numbers are hand-authored.

## Status: the first grid did not reproduce the phenomenon

Worth stating up front, because it is the reason the configuration below changed.

The original grid (p = 97, 50% train, 2 layers) produced **ordinary learning, not
grokking**. Chance on that task is 1/97 = 1.03%. At the first observation after
training saturated, test accuracy was already **37.5% — 36× chance** — and reached
97% two observations later. Test loss fell monotonically throughout, so there was
no memorize-without-generalize phase at all. The delay ratio was **3×**; published
runs are 10×–1000×.

What *did* hold, cleanly and monotonically, were the two trend claims: cutting
training data 70% → 30% delayed generalization **13×**, and switching weight decay
off delayed it **5.7×**.

Four things were wrong with the setup, all fixed here:

| Problem | Fix |
|---|---|
| p = 97 at 50% is Power et al.'s setting for **division**; this repo trains **addition**, which is commutative and much easier | p = 113 at 30% — the setting Nanda et al. and Omnigrok both report grokking for on addition |
| `init std = 0.02` is small, and Omnigrok shows small init **removes** grokking | `--init_scale` knob, swept 1 / 3 / 8 in the grid |
| No LR warmup, despite the study note specifying one | linear warmup over 10 updates |
| `log_every=100` put the first observation at step 100, after memorization had already finished | log every step to 300, every 10th to 3k, every 100th after |

Two real bugs went with them: `grokStep` was computed on the **downsampled** export
grid rather than the full history (so the headline number was quantized to whatever
the plot grid allowed), and the "second seed" run passed the same seed to both the
initializer and the train/test split, so it resampled the data instead of isolating
init variance.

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

p = 113, 1 layer, d_model 128, 4 heads, full-batch AdamW (lr 1e-3, β = 0.9/0.98),
40k steps. Weight decay applies to matrices and embeddings only — not to LayerNorm
gains or biases (see *Instability* below).

| id | wd | train frac | init scale | question |
|---|---|---|---|---|
| `canonical` | 1.0 | 0.3 | 1 | does the phenomenon appear at the published setting? |
| `canonical-s1` | 1.0 | 0.3 | 1 | seed sensitivity, with the split held fixed |
| `wd0` | 0.0 | 0.3 | 1 | is weight decay the lever? |
| `init3` / `init8` | 1.0 | 0.3 | 3 / 8 | Omnigrok: does larger init lengthen the delay? |
| `frac0.2` | 1.0 | 0.2 | 1 | below the critical data size — does it stop generalizing? |
| `frac0.5` | 1.0 | 0.5 | 1 | the old setting, as a control against the previous grid |

## How to tell whether it actually grokked

`run_grid.py` prints this table, and the JSON carries the same fields per run:

- **`memStep`** — first step with `trainAcc ≥ 0.99`
- **`grokStep`** — first step with `testAcc ≥ 0.9`
- **`delayRatio`** — `grokStep / memStep`. **This is the claim.** Published grokking
  is 10×–1000×. A ratio near 1 means the model generalized as it memorized.
- **`testFloorXChance`** — the lowest test accuracy, in multiples of chance (1/p),
  measured *only* at steps where training was genuinely saturated. Grokking needs
  this near **1×**. Divergence points are excluded on purpose: a low test score
  while train has collapsed is a broken model, not a plateau, and counting it is
  the easiest way to manufacture a grokking claim from a run that has none.

Both conditions must hold. A large delay with a floor at 36× chance is a slow
learner, not a grokker.

## Instability

With `wd=1.0` applied uniformly to *every* parameter, all four decayed runs in the
old grid showed recurring loss spikes — train and test collapsing together, then
recovering — while the `wd=0` control showed none. Once train loss is ~0.02 the
gradients are tiny, decay dominates, LayerNorm gains get shrunk toward zero, the
logits collapse, and the circuit re-inflates. Excluding `ndim < 2` parameters from
decay (standard nanoGPT practice) should remove it.

One artifact this produced is worth naming: the old seed-1 run *ended* at 41%
train/test accuracy, which reads like the circuit being destroyed. It was a
truncation artifact — step 18800 was a healthy 100/100, the run simply stopped
mid-spike, and every earlier spike had self-recovered.

## Honesty

Absolute step counts depend on seed, weight decay, data fraction, and init scale,
and will **not** match the paper's — the goal is the *phenomenon* (a plateau at
chance, then a phase transition) and the *trends* (weight decay and data fraction
moving the timing). Those are separate claims and the repo reports them separately:
you can reproduce the trends while failing to reproduce the phenomenon, which is
exactly what the first grid did. Don't let a clean trend table stand in for a curve
that never plateaued.
