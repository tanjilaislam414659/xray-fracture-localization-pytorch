import numpy as np


def iou(box, targets):
    mins = np.maximum(box[:2], targets[:, :2])
    maxs = np.minimum(box[2:], targets[:, 2:])
    intersection = np.prod(np.maximum(maxs - mins, 0), axis=1)
    areas = np.prod(box[2:] - box[:2]) + np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    return intersection / np.maximum(areas - intersection, 1e-8)


def match_predictions(targets, predictions):
    """Rank detections by score and match each to one available ground-truth box."""
    truth = {key: np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
             for key, boxes in targets.items()}
    claimed = {key: np.zeros(len(boxes), dtype=bool) for key, boxes in truth.items()}
    ranked = [(float(score), key, index, box)
              for key, items in predictions.items()
              for index, (box, score) in enumerate(zip(items["boxes"], items["scores"], strict=True))]
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    matches = []
    for score, key, index, box in ranked:
        overlaps = iou(np.asarray(box), truth[key])
        available = np.where(claimed[key], -1, overlaps)
        match = int(available.argmax()) if available.size and available.max() >= 0.50 else None
        if match is not None:
            claimed[key][match] = True
        matches.append((score, key, index, match))
    return matches


def detection_metrics(targets, predictions, threshold=None):
    matches = match_predictions(targets, predictions)
    gt = sum(map(len, targets.values()))
    scores = np.asarray([item[0] for item in matches])
    tp = np.cumsum([item[3] is not None for item in matches], dtype=int)
    fp = np.arange(1, len(tp) + 1) - tp
    recall = tp / max(gt, 1)
    precision = tp / np.maximum(tp + fp, 1)
    precision_envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.searchsorted(recall, np.linspace(0, 1, 101))
    ap = np.mean(np.append(precision_envelope, 0)[points]) if gt else None

    f1 = 2 * tp / np.maximum(gt + tp + fp, 1)
    if threshold is None:
        # Compare thresholds at the end of each run of tied scores. Favor higher thresholds.
        eligible = np.flatnonzero(np.append(scores[:-1] != scores[1:], True)) if scores.size else []
        index = eligible[np.argmax(f1[eligible])] if len(eligible) else None
        threshold = float(scores[index]) if index is not None and f1[index] > 0 else 1.0
    selected = int(np.count_nonzero(scores >= threshold))
    hits = int(tp[selected - 1]) if selected else 0
    return {
        "ap50": float(ap) if ap is not None else None, "images": len(targets),
        "positive_images": sum(bool(len(boxes)) for boxes in targets.values()), "gt_boxes": gt,
        "threshold": threshold, "precision": hits / max(selected, 1), "recall": hits / max(gt, 1),
        "f1": 2 * hits / max(gt + selected, 1),
        "tp": hits, "fp": selected - hits, "fn": gt - hits,
    }, matches
