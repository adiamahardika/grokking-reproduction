"""Downsample raw training histories and emit ``grokkingRuns.json``.

The portfolio's interactive imports this JSON directly, so keep it small:
log-spaced downsampling to ~150 points per run renders identically to the full
curve on a log-x axis while keeping the file tens of KB.

``grokStep`` is derived from the real ``testAcc`` crossing 0.9 — never hand-set.
"""
import json
import math


def log_spaced_indices(steps, n_points=150):
    """Indices whose ``steps`` values are ~evenly spaced on a log axis."""
    n = len(steps)
    if n <= n_points:
        return list(range(n))
    lo, hi = math.log10(max(steps[0], 1)), math.log10(steps[-1])
    targets = [10 ** (lo + (hi - lo) * i / (n_points - 1)) for i in range(n_points)]
    picked, j = [], 0
    for t in targets:
        while j < n - 1 and steps[j] < t:
            j += 1
        if not picked or picked[-1] != j:
            picked.append(j)
    return picked


def grok_step(steps, test_acc, threshold=0.9):
    for s, a in zip(steps, test_acc):
        if a >= threshold:
            return int(s)
    return None


def downsample_run(hist, n_points=150):
    idx = log_spaced_indices(hist["steps"], n_points)
    pick = lambda arr, nd: [round(arr[i], nd) for i in idx]
    return {
        "steps": [int(hist["steps"][i]) for i in idx],
        "trainAcc": pick(hist["trainAcc"], 4),
        "testAcc": pick(hist["testAcc"], 4),
        "trainLoss": pick(hist["trainLoss"], 3),
        "testLoss": pick(hist["testLoss"], 3),
    }


def build_runs_json(runs, meta, out_path="grokkingRuns.json", n_points=150):
    """``runs``: list of {id, weightDecay, trainFraction, seed, history}."""
    payload = {"meta": meta, "runs": []}
    for r in runs:
        ds = downsample_run(r["history"], n_points)
        payload["runs"].append({
            "id": r["id"],
            "weightDecay": r["weightDecay"],
            "trainFraction": r["trainFraction"],
            "seed": r.get("seed", 0),
            "grokStep": grok_step(ds["steps"], ds["testAcc"]),
            **ds,
        })
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"wrote {out_path} with {len(payload['runs'])} runs")
    return payload
