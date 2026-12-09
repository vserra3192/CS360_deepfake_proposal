"""Tie-aware AUC, fixed thresholds, and paired cluster bootstrap."""
from collections import defaultdict
import numpy as np


def auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    positive, negative = int(sum(labels == 1)), int(sum(labels == 0))
    if not positive or not negative:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) /
                 (positive * negative))


def metrics(rows, threshold):
    labels = np.array([r["label"] for r in rows])
    scores = np.array([r["score"] for r in rows])
    positive, negative = labels == 1, labels == 0
    return {
        "n": len(rows), "n_real": int(sum(negative)), "n_fake": int(sum(positive)),
        "auc": auc(labels, scores),
        "missed_fake_rate": float(np.mean(scores[positive] < threshold)) if positive.any() else None,
        "false_positive_rate": float(np.mean(scores[negative] >= threshold)) if negative.any() else None,
    }


def choose_threshold(rows):
    if {r["label"] for r in rows} != {0, 1}:
        raise ValueError("Threshold calibration needs both validation classes")
    scores = sorted({r["score"] for r in rows})
    candidates = [float(np.nextafter(scores[-1], np.inf)), *scores]
    # Minimize FNR + FPR (maximize balanced accuracy). Ties: nearest 0.5,
    # then larger threshold. Test data and edited validation are never used.
    def objective(threshold):
        result = metrics(rows, threshold)
        return (result["missed_fake_rate"] + result["false_positive_rate"],
                abs(threshold - .5), -threshold)
    return min(candidates, key=objective)


def aggregate_videos(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["video_id"]].append(row)
    return [dict(items[0], score=float(np.mean([r["score"] for r in items])),
                 sample_id=video) for video, items in sorted(buckets.items())]


def bootstrap(baseline, edited, threshold, iterations, seed):
    """Same sampled source groups for baseline and edited; preserve multiplicity."""
    groups = sorted({r["source_group"] for r in baseline})
    by_base, by_edit = defaultdict(list), defaultdict(list)
    for row in baseline:
        by_base[row["source_group"]].append(row)
    for row in edited:
        by_edit[row["source_group"]].append(row)
    rng = np.random.default_rng(seed)
    values = defaultdict(list)
    for _ in range(iterations):
        drawn = rng.choice(groups, len(groups), replace=True)
        b = metrics([r for g in drawn for r in by_base[g]], threshold)
        e = metrics([r for g in drawn for r in by_edit[g]], threshold)
        for key in ("auc", "missed_fake_rate", "false_positive_rate"):
            if b[key] is not None and e[key] is not None:
                values[key].append(e[key])
                values[key + "_delta"].append(e[key] - b[key])
    result = {}
    for key in ("auc", "missed_fake_rate", "false_positive_rate"):
        for name in (key, key + "_delta"):
            samples = values[name]
            result[name + "_ci_low"] = float(np.quantile(samples, .025)) if len(samples) >= 2 else None
            result[name + "_ci_high"] = float(np.quantile(samples, .975)) if len(samples) >= 2 else None
        result[key + "_bootstrap_valid"] = len(values[key])
    return result
