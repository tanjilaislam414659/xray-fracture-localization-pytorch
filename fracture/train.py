import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .detector import FractureDetector, WEIGHTS, detect, detection_loss
from .metrics import detection_metrics
from .prepare import INDEX, write_json
from .training_data import FractureSet, collate, read_manifest


def cpu_setup(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, state):
    partial = path.with_suffix(".pt.tmp")
    torch.save(state, partial)
    partial.replace(path)


def restore_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FractureDetector().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


@torch.inference_mode()
def predict_split(model, loader):
    model.eval()
    targets, predictions = {}, {}
    for images, boxes, mappings, ids in loader:
        logits, deltas = model(images)
        detected = detect(logits, deltas, [mapping.content for mapping in mappings])
        for key, target, mapping, (pred, scores) in zip(ids, boxes, mappings, detected, strict=True):
            targets[key] = mapping.inverse(target).tolist()
            predictions[key] = {"boxes": mapping.inverse(pred.numpy()).tolist(),
                                "scores": scores.tolist()}
    return targets, predictions


def train(args):
    cpu_setup(args.threads)
    manifest, signature = read_manifest(args.index)
    train_set = FractureSet(manifest, args.index, "train", args.mode, 48 if args.smoke else None)
    val_set = FractureSet(manifest, args.index, "val", args.mode, 24 if args.smoke else None)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate)
    config = {
        "mode": args.mode, "smoke": args.smoke, "manifest_sha256": signature,
        "size": manifest["size"], "batch_size": args.batch_size, "seed": args.seed,
        "threads": args.threads, "backbone_lr": 0.0004, "head_lr": 0.0015,
    }

    args.run.mkdir(parents=True, exist_ok=True)
    last_path = args.run / "last.pt"
    best_path = args.run / "best.pt"
    torch.manual_seed(args.seed)
    model = FractureDetector(None if last_path.exists() else args.weights)
    model.to(memory_format=torch.channels_last)
    trunk = [*model.middle.parameters(), *model.deep.parameters()]
    trunk_ids = {id(parameter) for parameter in trunk}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in trunk_ids]
    optimizer = torch.optim.AdamW([
        {"params": trunk, "lr": config["backbone_lr"]},
        {"params": head, "lr": config["head_lr"]},
    ], weight_decay=0.0001)

    history = []
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError(f"{last_path} uses a different experiment configuration")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        print(f"Restored epoch {len(history)} from {last_path}", flush=True)

    best = max(history, key=lambda row: row["ap50"]) if history else None
    print(f"{args.mode}: {len(train_set)} train images, {len(val_set)} validation images, "
          f"{sum(p.numel() for p in model.parameters()):,} model parameters", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        begin = time.perf_counter()
        torch.manual_seed(args.seed + epoch)
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                            collate_fn=collate, generator=generator)
        model.train()
        total_loss = 0.0
        for batch, (images, boxes, _, _) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = detection_loss(*model(images), boxes)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {batch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total_loss += loss.detach().item()
            if batch % 50 == 0:
                print(f"{args.mode} epoch {epoch}, batch {batch}/{len(loader)}, "
                      f"{time.perf_counter() - begin:.1f}s", flush=True)

        validation, _ = detection_metrics(*predict_split(model, val_loader))
        record = {"epoch": epoch, "train_loss": total_loss / len(loader),
                  "seconds": round(time.perf_counter() - begin, 2), **validation}
        history.append(record)
        state = {"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "history": history}
        if best is None or record["ap50"] > best["ap50"]:
            best = record
            save_checkpoint(best_path, {"config": config, "model": state["model"], "validation": best})
        save_checkpoint(last_path, state)
        print(f"{args.mode} epoch {epoch}: loss={record['train_loss']:.4f}, "
              f"val AP50={record['ap50']:.4f}, {record['seconds']:.1f}s", flush=True)

    report = {"config": config, "train_images": len(train_set), "val_images": len(val_set),
              "train_positive_images": sum(row["fractured"] for row in train_set.rows),
              "best_validation": best, "history": history}
    write_json(args.run / "training.json", report)
    if args.smoke:
        write_json(Path("reports/smoke.json"), report)


def main():
    parser = argparse.ArgumentParser(description="Train the CPU FracAtlas detector")
    parser.add_argument("--mode", choices=["gray", "clahe"], required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=93)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size, and threads must be positive")
    train(args)


if __name__ == "__main__":
    main()
