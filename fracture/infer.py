import argparse
from pathlib import Path

import torch

from .detector import detect
from .imaging import overlay, preprocess, read_gray, save_image
from .prepare import write_json
from .train import cpu_setup, restore_model


@torch.inference_mode()
def infer(checkpoint, image, output, threshold=None):
    if image.resolve() == output.resolve():
        raise ValueError("Choose an output path distinct from the original X-ray")
    model, state = restore_model(checkpoint)
    if threshold is None:
        threshold = state["validation"]["threshold"]
    mode, size = state["config"]["mode"], state["config"]["size"]
    gray = read_gray(image)
    square, mapping = preprocess(gray, size, mode)
    logits, regression = model(torch.from_numpy(square)[None, None])
    boxes, scores = next(detect(logits, regression, [mapping.content]))
    keep = scores >= threshold
    boxes = mapping.inverse(boxes[keep].numpy())
    confidences = scores[keep].tolist()
    save_image(overlay(gray, boxes, confidences), output)
    write_json(output.with_suffix(output.suffix + ".json"), {
        "image": image.as_posix(), "checkpoint": checkpoint.as_posix(),
        "image_size": [mapping.width, mapping.height], "threshold": threshold, "preprocessing": mode,
        "detections": [{"box_xyxy": box, "score": score}
                       for box, score in zip(boxes.tolist(), confidences, strict=True)],
    })
    print(f"Saved {output} ({len(boxes)} detections at score >= {threshold:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Save fracture detections over an X-ray")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threshold is not None and not 0.005 <= args.threshold <= 1:
        parser.error("--threshold must be between 0.005 and 1")
    cpu_setup(args.threads)
    infer(args.checkpoint, args.image, args.output, args.threshold)


if __name__ == "__main__":
    main()
