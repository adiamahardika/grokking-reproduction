"""Train the grokking model on (a + b) mod p and log train/test curves.

Sequence format is 4 tokens: [a] [+] [b] [=]; the model predicts (a + b) mod p at
the final position. The train/test split is drawn once from a fixed seed and frozen
for the whole run (never reshuffled). Training is full-batch AdamW, and we count
optimization *steps*, not epochs.

Usage (single run):
    python train.py --weight_decay 1.0 --train_fraction 0.5 --steps 100000

Or import ``run_training(...)`` from the notebook / grid runner.
"""
import argparse

import torch
import torch.nn.functional as F

from model import GrokkingTransformer


def make_dataset(p, device):
    """All p*p examples of (a + b) mod p as [a, '+', b, '='] -> answer."""
    a = torch.arange(p, device=device).repeat_interleave(p)
    b = torch.arange(p, device=device).repeat(p)
    plus = torch.full_like(a, p)        # '+' token id = p
    eq = torch.full_like(a, p + 1)      # '=' token id = p + 1
    x = torch.stack([a, plus, b, eq], dim=1)   # (p*p, 4)
    y = (a + b) % p                            # (p*p,)
    return x, y


def split_dataset(n, train_fraction, seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=g).to(device)
    n_train = int(round(train_fraction * n))
    return perm[:n_train], perm[n_train:]


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return acc, loss


def should_log(step, steps):
    """Dense early, sparse late — the transition is what we're measuring.

    A flat ``log_every=100`` made the first observation after step 1 land at step 100, by which
    point training accuracy was already ~100%. That makes "when did it memorize?" unmeasurable and
    resolves the whole transition in two or three points. Log every step through 300, every 10th to
    3k, every 100th after. export_runs.py log-downsamples anyway, so the JSON stays the same size.
    """
    if step <= 300:
        return True
    if step <= 3000:
        return step % 10 == 0
    return step % 100 == 0 or step == steps


def run_training(weight_decay=1.0, train_fraction=0.3, p=113, d_model=128,
                 n_heads=4, n_layers=2, lr=1e-3, steps=100000, seed=0,
                 split_seed=0, init_scale=1.0, warmup_steps=10, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    x, y = make_dataset(p, device)
    # split_seed is deliberately separate from seed: passing `seed` to both meant a "second seed"
    # run resampled the train/test split as well as the init, so it isolated nothing. Hold the
    # split fixed across seeds and the seed comparison actually measures init variance.
    train_idx, test_idx = split_dataset(x.shape[0], train_fraction, split_seed, device)
    xtr, ytr = x[train_idx], y[train_idx]
    xte, yte = x[test_idx], y[test_idx]

    model = GrokkingTransformer(vocab_size=p + 2, seq_len=4, d_model=d_model,
                                n_heads=n_heads, n_layers=n_layers,
                                init_scale=init_scale).to(device)
    # Decay only the matrices (weights + embeddings). Applying wd=1.0 uniformly also shrank every
    # LayerNorm gain and bias toward zero, which is what produced the recurring loss spikes: the
    # residual stream needs its scale, gradients vanish once train loss is ~0.02, decay dominates,
    # the logits collapse, and the circuit re-inflates. The wd=0 control showed zero such spikes.
    decay = [q for q in model.parameters() if q.ndim >= 2]
    no_decay = [q for q in model.parameters() if q.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.98))
    # Linear warmup over the first few updates, as in Power et al. (and as this repo's own study
    # note already specified). Without it the first full-batch steps are large enough to memorize
    # almost immediately, which compresses the phenomenon out of existence.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warmup_steps, 1)))

    history = {"steps": [], "trainAcc": [], "testAcc": [],
               "trainLoss": [], "testLoss": []}

    for step in range(1, steps + 1):
        model.train()
        logits = model(xtr)
        loss = F.cross_entropy(logits, ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if should_log(step, steps):
            tr_acc, tr_loss = evaluate(model, xtr, ytr)
            te_acc, te_loss = evaluate(model, xte, yte)
            history["steps"].append(step)
            history["trainAcc"].append(tr_acc)
            history["testAcc"].append(te_acc)
            history["trainLoss"].append(tr_loss)
            history["testLoss"].append(te_loss)
            print(f"step {step:>6} | train acc {tr_acc:.3f} loss {tr_loss:.3f} "
                  f"| test acc {te_acc:.3f} loss {te_loss:.3f}")

    return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight_decay", type=float, default=1.0)
    ap.add_argument("--train_fraction", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--init_scale", type=float, default=1.0)
    ap.add_argument("--warmup_steps", type=int, default=10)
    args = ap.parse_args()
    run_training(weight_decay=args.weight_decay, train_fraction=args.train_fraction,
                 steps=args.steps, seed=args.seed, p=args.p,
                 split_seed=args.split_seed, init_scale=args.init_scale,
                 warmup_steps=args.warmup_steps)
