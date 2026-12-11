import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from .imaging import overlay, read_gray, save_grid
from .metrics import detection_metrics, iou
from .prepare import INDEX, RAW, write_json
from .train import cpu_setup, predict_split, restore_model
from .training_data import FractureSet, collate, read_manifest


def choose_cases(targets, predictions, matches, threshold):
    hits, false_positives = {}, {}
    seen = {key: set() for key in targets}
    for score, key, index, match in matches:
        if score < threshold:
            break
        if match is None:
            false_positives.setdefault(key, (score, index))
        else:
            hits.setdefault(key, score)
            seen[key].add(match)

    cases = []
    if hits:
        key = max(hits, key=hits.get)
        cases.append(("Matched fracture", key, None))
    misses = [(key, index) for key, boxes in targets.items()
              for index in range(len(boxes)) if index not in seen[key]]
    for explain, check in (
        ("Miss without a box", lambda key: not any(score >= threshold for score in predictions[key]["scores"])),
        ("Localization miss", lambda key: key in false_positives),
    ):
        missed = next(((key, index) for key, index in misses if check(key)), None)
        if missed is not None:
            cases.append((explain, *missed))
    negative_errors = {key: score for key, (score, _) in false_positives.items() if not targets[key]}
    if negative_errors:
        cases.append(("False positive on a negative", max(negative_errors, key=negative_errors.get), None))
    elif false_positives:
        key = max(false_positives, key=false_positives.get)
        cases.append(("Unmatched detection", key, None))
    if not cases:
        cases.append(("Held-out example", next(iter(targets)), None))
    return cases


def build_examples(rows, targets, predictions, matches, threshold, raw, output):
    panels, examples = [], []
    for title, key, missed_index in choose_cases(targets, predictions, matches, threshold):
        image_path = raw / rows[key]["path"]
        gray = read_gray(image_path)
        result = predictions[key]
        kept = [(box, score) for box, score in zip(result["boxes"], result["scores"], strict=True)
                if score >= threshold]
        boxes = [box for box, _ in kept]
        scores = [score for _, score in kept]
        detail = f"{len(boxes)} above threshold"
        best_iou = None
        if missed_index is not None and boxes:
            best_iou = float(iou(np.asarray(targets[key][missed_index]), np.asarray(boxes)).max())
            detail += f"  ·  missed box IoU {best_iou:.2f}"
        panels.append([
            (overlay(gray, targets[key], max_edge=288), f"{key}  ·  {title}"),
            (overlay(gray, boxes, scores, max_edge=288, color="#ffc668"), detail),
        ])
        examples.append({"image_id": key, "image": image_path.as_posix(), "case": title,
                         "ground_truth_boxes": len(targets[key]), "predicted_boxes": len(boxes),
                         "highest_retained_score": max(scores, default=None), "missed_box_index": missed_index,
                         "best_retained_iou_for_miss": best_iou})
    save_grid(panels, ["Ground truth", "Model predictions"], output)
    return examples


def evaluate(args):
    cpu_setup(args.threads)
    manifest, signature = read_manifest(args.index)
    comparisons = []
    settings = []
    for run in (args.gray, args.clahe):
        report = json.loads((run / "training.json").read_text(encoding="utf-8"))
        config = report["config"]
        if config["smoke"] or config["manifest_sha256"] != signature:
            raise ValueError(f"{run} is a smoke run or used a different dataset manifest")
        comparisons.append({"checkpoint": (run / "best.pt").as_posix(), "mode": config["mode"],
                            "epochs_run": len(report["history"]), "train_images": report["train_images"],
                            "validation": report["best_validation"]})
        settings.append({key: value for key, value in config.items() if key != "mode"})
    if ([candidate["mode"] for candidate in comparisons] != ["gray", "clahe"]
            or settings[0] != settings[1] or comparisons[0]["epochs_run"] != comparisons[1]["epochs_run"]):
        raise ValueError("The grayscale and CLAHE runs must share training settings and epoch budgets")
    chosen = max(comparisons, key=lambda row: row["validation"]["ap50"])
    model, checkpoint = restore_model(Path(chosen["checkpoint"]))
    if checkpoint["validation"] != chosen["validation"] or checkpoint["config"]["mode"] != chosen["mode"]:
        raise ValueError("Selected checkpoint disagrees with its training report")
    threshold = chosen["validation"]["threshold"]
    test = FractureSet(manifest, args.index, "test", chosen["mode"])
    loader = DataLoader(test, batch_size=settings[0]["batch_size"], collate_fn=collate)
    targets, predictions = predict_split(model, loader)
    metrics, matches = detection_metrics(targets, predictions, threshold=threshold)
    examples = build_examples({row["image_id"]: row for row in test.rows}, targets, predictions,
                              matches, threshold, args.raw, args.reports / "test-examples.png")
    demo = next((example for example in examples if example["predicted_boxes"]), examples[0])
    report = {
        "selection": "Best validation AP50 across epochs and preprocessing. The score threshold maximizes validation F1.",
        "validation_runs": comparisons, "selected_mode": chosen["mode"],
        "selected_checkpoint": chosen["checkpoint"], "test": metrics, "examples": examples,
        "demo": {"checkpoint": chosen["checkpoint"], "image": demo["image"]},
    }
    write_json(args.reports / "results.json", report)
    write_json(args.outputs / "held-out-predictions.json", {"targets": targets, "predictions": predictions})
    print(json.dumps({"selected_mode": chosen["mode"], "test": metrics, "demo": report["demo"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Select on validation and evaluate once on the held-out split")
    parser.add_argument("--gray", type=Path, default=Path("runs/gray"))
    parser.add_argument("--clahe", type=Path, default=Path("runs/clahe"))
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--outputs", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--threads", type=int, default=4)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
