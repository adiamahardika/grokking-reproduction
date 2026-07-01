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


def run_training(weight_decay=1.0, train_fraction=0.5, p=97, d_model=128,
                 n_heads=4, n_layers=2, lr=1e-3, steps=100000, seed=0,
                 log_every=100, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    x, y = make_dataset(p, device)
    train_idx, test_idx = split_dataset(x.shape[0], train_fraction, seed, device)
    xtr, ytr = x[train_idx], y[train_idx]
    xte, yte = x[test_idx], y[test_idx]

    model = GrokkingTransformer(vocab_size=p + 2, seq_len=4, d_model=d_model,
                                n_heads=n_heads, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98),
                            weight_decay=weight_decay)

    history = {"steps": [], "trainAcc": [], "testAcc": [],
               "trainLoss": [], "testLoss": []}

    for step in range(1, steps + 1):
        model.train()
        logits = model(xtr)
        loss = F.cross_entropy(logits, ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step == 1 or step % log_every == 0 or step == steps:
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
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    run_training(weight_decay=args.weight_decay, train_fraction=args.train_fraction,
                 steps=args.steps, seed=args.seed, p=args.p, log_every=args.log_every)
