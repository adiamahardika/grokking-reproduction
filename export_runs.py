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


def first_cross(steps, series, threshold):
    for s, a in zip(steps, series):
        if a >= threshold:
            return int(s)
    return None


def delay_ratio(mem_step, grok_step_):
    """Steps-to-generalize / steps-to-memorize — the number that decides the claim.

    Grokking is a *separation* between two events, so the honest headline is their ratio, not the
    absolute step count. Published runs sit around 10x-1000x. A ratio near 1 means the model
    generalized as it memorized, which is ordinary learning, not grokking.
    """
    if not mem_step or not grok_step_:
        return None
    return round(grok_step_ / mem_step, 1)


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
        h = r["history"]
        ds = downsample_run(h, n_points)
        # Derive the milestones from the FULL history, never the downsampled arrays. The old code
        # read them off `ds`, so every milestone was quantized to the log-spaced export grid — which
        # is ~1000+ steps coarse out where a real grokking transition happens. The published
        # "steps to generalize" would have been rounded to whatever the plot grid allowed.
        mem = first_cross(h["steps"], h["trainAcc"], 0.99)
        grok = first_cross(h["steps"], h["testAcc"], 0.9)
        # Lowest test accuracy at points where training was genuinely saturated. Divergence points
        # (train fell back below 0.99) are excluded: a low test score there reflects a broken model,
        # not a plateau, and reading it as a plateau is the easiest way to fake a grokking claim.
        floor = min((a for s, a, t in zip(h["steps"], h["testAcc"], h["trainAcc"])
                     if mem and s >= mem and t >= 0.99), default=None)
        payload["runs"].append({
            "id": r["id"],
            "weightDecay": r["weightDecay"],
            "trainFraction": r["trainFraction"],
            "seed": r.get("seed", 0),
            "initScale": r.get("initScale", 1.0),
            "memStep": mem,
            "grokStep": grok,
            "delayRatio": delay_ratio(mem, grok),
            # As a multiple of chance (1/p). Grokking needs this at ~1; anything well above it means
            # the model was already generalizing when it finished memorizing.
            "testFloorXChance": (round(floor * meta["p"], 1) if floor is not None else None),
            **ds,
        })
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"wrote {out_path} with {len(payload['runs'])} runs")
    return payload
