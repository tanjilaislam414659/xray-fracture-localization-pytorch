import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np

from .imaging import Letterbox, overlay, preprocess, read_gray, save_grid


RAW = Path("data/raw/FracAtlas")
INDEX = Path("data/prepared")
SOURCE = {
    "version": 7,
    "doi": "10.6084/m9.figshare.22363012.v7",
    "file_id": 65518038,
    "archive_md5": "fe9da2c7c285915ebee69dfdab8fd396",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def inspect_image(path, size):
    try:
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None, None
    try:
        gray = read_gray(path)
        height, width = gray.shape
        pixel_hash = hashlib.sha256(f"{width}x{height}:".encode())
        pixel_hash.update(gray)
        variants = [preprocess(gray, size, mode)[0] for mode in ("gray", "clahe")]
        return file_hash, (width, height, pixel_hash.hexdigest(), variants)
    except (OSError, ValueError, cv2.error):
        return file_hash, None


def group_split(records, seed):
    """Keep transitive patient and pixel matches together, stratified by fracture label."""
    roots = list(range(len(records)))

    def find(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    seen = {}
    for index, row in enumerate(records):
        for field in ("pixel_sha256", "patient"):
            if row[field]:
                first = seen.setdefault((field, row[field]), index)
                roots[find(index)] = find(first)

    groups = defaultdict(list)
    for index, row in enumerate(records):
        groups[find(index)].append(row)
    strata = defaultdict(list)
    for group in groups.values():
        strata[tuple(sorted({row["fractured"] for row in group}))].append(group)

    rng = random.Random(seed)
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    for stratum, homogeneous_groups in sorted(strata.items()):
        total = sum(map(len, homogeneous_groups))
        allocated = Counter()
        rng.shuffle(homogeneous_groups)
        for group in homogeneous_groups:
            split = max(ratios, key=lambda name: ratios[name] * total - allocated[name])
            allocated[split] += len(group)
            for row in group:
                row["split"] = split
                row["group"] = group[0]["image_id"]


def validate_annotations(width, height, label, expected_count, coco_row, annotations):
    issues, boxes = [], []
    if coco_row and (width, height) != (coco_row["width"], coco_row["height"]):
        issues.append("coco_dimensions_mismatch")
    for annotation in annotations:
        try:
            x, y, w, h = annotation.get("bbox", [])
            end_x, end_y = x + w, y + h
            finite = all(math.isfinite(v) for v in (x, y, end_x, end_y))
        except (ValueError, TypeError, OverflowError):
            issues.append("invalid_box")
            continue
        # Permit floating-point noise at the image boundary, then clamp that noise.
        if (not finite or w <= 0 or h <= 0 or x < -1e-4 or y < -1e-4
                or end_x > width + 1e-4 or end_y > height + 1e-4):
            issues.append("invalid_box")
            continue
        left, top, right, bottom = max(0, x), max(0, y), min(width, end_x), min(height, end_y)
        if right <= left or bottom <= top:
            issues.append("invalid_box")
            continue
        boxes.append([left, top, right, bottom])
    if expected_count != len(annotations):
        issues.append("metadata_box_count_mismatch")
    if label != bool(annotations):
        issues.append("metadata_coco_label_conflict")
    return boxes, issues


def add_preprocessing_grid(records, raw, size, output):
    training = [row for row in records if row["split"] == "train"]
    selectors = [
        ("Multiple fractures", lambda row: len(row["boxes"]) > 1),
        ("One fracture", lambda row: len(row["boxes"]) == 1 and row["width"] > row["height"]),
        ("Verified negative", lambda row: not row["fractured"]),
    ]
    rows = []
    for label, check in selectors:
        candidate = next((row for row in training if check(row)), None)
        if candidate is None:
            continue
        gray = read_gray(raw / candidate["path"])
        original_boxes = candidate["boxes"]
        panels = [(overlay(gray, original_boxes, max_edge=288),
                   f'{candidate["image_id"]}  ·  {gray.shape[1]} x {gray.shape[0]}')]
        for mode in ("gray", "clahe"):
            canvas, mapping = preprocess(gray, size, mode)
            panels.append((overlay(canvas, mapping.forward(original_boxes)), label))
        rows.append(panels)
    save_grid(rows, ["Original grayscale", "Resize and pad", "Resize, CLAHE, and pad"], output)


def prepare(raw, index, report_dir, size, seed):
    with (raw / "dataset.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        metadata = {row["image_id"]: row for row in reader}
    patient_columns = [column for column in columns if "".join(
        char for char in column.lower() if char.isalnum()
    ) in {"patientid", "patientidentifier", "subjectid", "subjectidentifier"}]
    coco_path = raw / "Annotations/COCO JSON/COCO_fracture_masks.json"
    coco = json.loads(coco_path.read_text(encoding="utf-8-sig"))
    coco_by_name = {row["file_name"]: row for row in coco["images"]}
    coco_ids = {row["id"] for row in coco["images"]}
    categories = {row["id"] for row in coco["categories"] if row["name"] == "fractured"}
    annotations = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation["category_id"] not in categories or annotation["image_id"] not in coco_ids:
            raise ValueError(f"Unexpected COCO annotation {annotation['id']}")
        annotations[annotation["image_id"]].append(annotation)

    paths = sorted(path for path in (raw / "images").rglob("*")
                   if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    path_counts = Counter(path.name for path in paths)
    issues = defaultdict(list)
    for name in sorted(metadata.keys() - path_counts.keys()):
        issues[name].append("metadata_image_missing")
    for name in sorted(coco_by_name.keys() - metadata.keys()):
        issues[name].append("coco_without_metadata")

    index.mkdir(parents=True, exist_ok=True)
    temporary = [index / f"{mode}.tmp.npy" for mode in ("gray", "clahe")]
    caches = [np.lib.format.open_memmap(path, mode="w+", dtype="uint8",
                                       shape=(len(paths), size, size)) for path in temporary]
    records, pixels, files = [], defaultdict(list), defaultdict(list)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, (path, (file_hash, decoded)) in enumerate(zip(
                paths, executor.map(inspect_image, paths, [size] * len(paths)), strict=True)):
            name = path.name
            relative = path.relative_to(raw).as_posix()
            meta, coco_row = metadata.get(name), coco_by_name.get(name)
            if meta is None:
                issues[name].append("image_without_metadata")
            if path_counts[name] > 1:
                issues[name].append("multiple_image_paths")
            if file_hash:
                files[file_hash].append(relative)
            if decoded is None:
                issues[name].append("unreadable_image")
                continue
            width, height, pixel_hash, variants = decoded
            pixels[pixel_hash].append(relative)
            if meta is None or path_counts[name] > 1:
                continue
            label = int(meta["fractured"])
            if label not in (0, 1):
                raise ValueError(f"Unexpected fracture label for {name}: {label}")
            if path.parent.name.casefold() != ("fractured" if label else "non_fractured"):
                issues[name].append("metadata_folder_label_conflict")
            raw_boxes = annotations[coco_row["id"]] if coco_row else []
            boxes, box_issues = validate_annotations(
                width, height, label, int(meta["fracture_count"]), coco_row, raw_boxes)
            issues[name].extend(box_issues)
            for cache, variant in zip(caches, variants, strict=True):
                cache[i] = variant
            records.append({
                "image_id": name, "path": relative, "width": width, "height": height,
                "fractured": label, "boxes": boxes, "pixel_sha256": pixel_hash,
                "patient": next((meta[col].strip() for col in patient_columns if meta[col]
                                 and meta[col].strip().lower() not in {"", "na", "n/a", "nan", "unknown"}), ""),
                "cache_index": i,
            })
            if (i + 1) % 500 == 0:
                print(f"Audited {i + 1}/{len(paths)} files", flush=True)

    for cache in caches:
        cache.flush()
    del cache, caches
    for temp, mode in zip(temporary, ("gray", "clahe"), strict=True):
        temp.replace(index / f"{mode}.npy")

    labels = defaultdict(list)
    for row in records:
        labels[row["pixel_sha256"]].append(row)
    binary_conflicts, box_conflicts = [], []
    for group in labels.values():
        if len(group) < 2:
            continue
        names = [row["image_id"] for row in group]
        binary_conflict = len({row["fractured"] for row in group}) > 1
        box_conflict = len({tuple(sorted(tuple(round(x, 3) for x in box)
                                         for box in row["boxes"]))
                           for row in group if row["fractured"]}) > 1
        if binary_conflict:
            binary_conflicts.append(names)
        if box_conflict:
            box_conflicts.append(names)
        if binary_conflict or box_conflict or any(issues[name] for name in names):
            for row in group:
                issues[row["image_id"]].append("duplicate_annotation_conflict")

    usable = [row for row in records if not issues[row["image_id"]]]
    group_split(usable, seed)
    splits = {}
    for split in ("train", "val", "test"):
        subset = [row for row in usable if row["split"] == split]
        splits[split] = {
            "images": len(subset), "fractured": sum(row["fractured"] for row in subset),
            "verified_negatives": sum(not row["fractured"] for row in subset),
            "boxes": sum(len(row["boxes"]) for row in subset),
        }
    audit = {
        "source": SOURCE, "metadata_columns": columns, "metadata_rows": len(metadata),
        "metadata_fracture_labels": dict(Counter(row["fractured"] for row in metadata.values())),
        "coco_images": len(coco["images"]), "coco_boxes": len(coco["annotations"]),
        "image_files": len(paths), "images_per_folder": dict(Counter(p.parent.name for p in paths)),
        "patient_identifier_columns": patient_columns,
        "usable_images_with_patient_identifier": sum(bool(row["patient"]) for row in usable),
        "issues_by_type": dict(Counter(issue for row in issues.values() for issue in row)),
        "issues_by_image": {name: sorted(set(values)) for name, values in sorted(issues.items()) if values},
        "excluded_metadata_ids": sum(bool(issues.get(name)) for name in metadata),
        "exact_file_duplicate_groups": [group for group in files.values() if len(group) > 1],
        "exact_gray_pixel_duplicate_groups": [group for group in pixels.values() if len(group) > 1],
        "duplicate_groups_with_binary_label_conflicts": binary_conflicts,
        "duplicate_groups_with_positive_box_conflicts": box_conflicts,
        "verified_negative_definition": "CSV fractured=0 and fracture_count=0, Non_fractured folder, and zero COCO boxes",
        "seed": seed, "splits": splits,
    }
    write_json(index / "manifest.json", {"source": SOURCE, "size": size, "records": usable})
    write_json(report_dir / "dataset-audit.json", audit)
    add_preprocessing_grid(usable, raw, size, report_dir / "preprocessing.png")
    print(json.dumps({key: audit[key] for key in ("issues_by_type", "splits")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Audit FracAtlas and build fixed image splits")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    if args.size < 64 or args.size % 32:
        parser.error("--size must be a multiple of 32 and at least 64")
    prepare(args.raw, args.index, args.reports, args.size, args.seed)


if __name__ == "__main__":
    main()
