#!/usr/bin/env python3
"""Paired PatchCore/RDS pixel evaluation on the paper's fixed-test folds."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import struct
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # avoid the local compatibility module

import numpy as np
from PIL import Image
from sklearn.model_selection import KFold

from relative_defect_score.adapters.patchcore import fit_patchcore, paired_maps

DATASETS = (
    "MeiweiPCB_AD", "PCBBank_AD", "VisAPCB_AD",
    "PCB_Soldering_Defect_AD", "RobustAD_PCB_AD", "VIADUCT_PCB_AD",
)
LEGACY = frozenset(DATASETS[:3])
EXT = frozenset((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"))
METRICS = ("Pixel AP", "F1-score", "Precision", "Recall", "FDR", "FPR")
UNIT_FIELDS = ("Method", *METRICS)
SUMMARY_FIELDS = ("Dataset", "Model", "Repetition", "Fold", "Seed", *UNIT_FIELDS)
RECORD = struct.Struct("<dQQ")


def images(directory):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return sorted(p.resolve(strict=True) for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in EXT)


def test_records(root):
    records = [(p, None, 0) for p in images(root / "test" / "good")]
    for defect in sorted((root / "test").iterdir()):
        if not defect.is_dir() or defect.name == "good":
            continue
        masks = {p.stem.removesuffix("_mask"): p
                 for p in images(root / "ground_truth" / defect.name)}
        for path in images(defect):
            if path.stem not in masks:
                raise ValueError(f"missing ground-truth mask: {path}")
            records.append((path, masks[path.stem], 1))
    if not records or {row[2] for row in records} != {0, 1}:
        raise ValueError(f"fixed test requires normal and defect images: {root}")
    return records


def _legacy_paths(folder, filename, dataset_root):
    path = folder / filename
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any("image_path" not in row for row in rows):
        raise ValueError(f"invalid legacy fold CSV: {path}")
    paths = []
    for row in rows:
        # Original manifests contain server-absolute names. Retain each
        # assignment while rebasing it to this user's processed dataset root.
        parts = Path(row["image_path"]).parts
        matches = [i for i, part in enumerate(parts) if part == dataset_root.name]
        if not matches:
            raise ValueError(f"legacy image is outside {dataset_root.name}: {row['image_path']}")
        relative = Path(*parts[matches[-1] + 1:])
        if relative.parts[:2] not in (("train", "good"), ("val", "good")):
            raise ValueError(f"invalid legacy development image: {row['image_path']}")
        paths.append((dataset_root / relative).resolve(strict=True))
    return paths


def split_for(name, root, legacy_root, repetition, fold):
    """Recreate research fold assignment; use the entire original fixed test."""
    pool = sorted(images(root / "train" / "good") + images(root / "val" / "good"))
    if len(pool) < 5 or len(set(pool)) != len(pool):
        raise ValueError(f"invalid normal development pool: {name}")
    records = test_records(root)
    if set(pool) & {row[0] for row in records}:
        raise ValueError(f"train/test leakage: {name}")
    seed = repetition - 1
    folder = (legacy_root / name / f"repeat_{repetition}" / f"fold_{fold}"
              if legacy_root is not None else None)
    required = ("train_good.csv", "val_good.csv", "fold_metadata.json")
    if name in LEGACY and folder is not None:
        present = [(folder / filename).is_file() for filename in required]
        if any(present) and not all(present):
            raise ValueError(f"incomplete legacy fold manifests: {folder}")
    if name in LEGACY and folder is not None and all(
            (folder / filename).is_file()
            for filename in required):
        train = _legacy_paths(folder, "train_good.csv", root)
        val = _legacy_paths(folder, "val_good.csv", root)
        metadata = json.loads((folder / "fold_metadata.json").read_text())
        if (metadata.get("group_split_available") is not False or
                metadata.get("repeat_seed") != seed or
                metadata.get("train_count") != len(train) or
                metadata.get("val_count") != len(val) or
                metadata.get("test_paths_fixed_count") != len(records)):
            raise ValueError(f"legacy fold metadata mismatch: {folder}")
    else:
        pairs = list(KFold(5, shuffle=True, random_state=seed).split(pool))
        train_i, val_i = pairs[fold - 1]
        train, val = [pool[i] for i in train_i], [pool[i] for i in val_i]
    if sorted(train + val) != pool or set(train) & set(val):
        raise ValueError(f"normal fold does not match development pool: {name}/{repetition}/{fold}")
    return train, records


def mask_array(path, shape):
    if path is None:
        return np.zeros(shape, dtype=np.uint8)
    with Image.open(path) as image:
        nearest = getattr(Image, "Resampling", Image).NEAREST
        return (np.asarray(image.convert("L").resize((shape[1], shape[0]), nearest)) > 0).astype(np.uint8)


def _make_run(path, score, mask):
    values = np.asarray(score)
    if values.ndim != 2 or values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(f"invalid pixel map shape/dtype: {values.shape}/{values.dtype}")
    if not np.isfinite(values).all() or mask.shape != values.shape:
        raise ValueError("invalid score or ground-truth pixels")
    flat = values.reshape(-1)
    labels = mask.reshape(-1)
    order = np.argsort(-flat, kind="stable")
    sorted_score, sorted_gt = flat[order], labels[order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    ends = np.r_[starts[1:], len(flat)]
    positives = np.add.reduceat(sorted_gt.astype(np.uint64), starts)
    with path.open("wb") as stream:
        for first, last, pos in zip(starts, ends, positives):
            stream.write(RECORD.pack(float(sorted_score[first]), int(pos), int(last - first - pos)))


def _read(stream):
    raw = stream.read(RECORD.size)
    if not raw:
        return None
    if len(raw) != RECORD.size:
        raise ValueError("truncated metric run")
    return RECORD.unpack(raw)


def _merge(paths, target):
    from contextlib import ExitStack
    with ExitStack() as stack:
        inputs = [stack.enter_context(p.open("rb")) for p in paths]
        output = stack.enter_context(target.open("wb"))
        heap = []
        for i, stream in enumerate(inputs):
            row = _read(stream)
            if row is not None:
                heapq.heappush(heap, (-row[0], i, row))
        pending = None
        while heap:
            _, i, row = heapq.heappop(heap)
            if pending is not None and pending[0] != row[0]:
                output.write(RECORD.pack(*pending))
                pending = None
            pending = row if pending is None else (row[0], pending[1] + row[1], pending[2] + row[2])
            nxt = _read(inputs[i])
            if nxt is not None:
                heapq.heappush(heap, (-nxt[0], i, nxt))
        if pending is not None:
            output.write(RECORD.pack(*pending))


def _rows(path):
    with path.open("rb") as stream:
        while (row := _read(stream)) is not None:
            yield row


def _evaluate(runs, positive, negative, temp):
    if not runs or not positive or not negative:
        raise ValueError("pixel metrics require both positive and negative pixels")
    generation = 0
    while len(runs) > 1:
        next_runs = []
        for start in range(0, len(runs), 16):
            group = runs[start:start + 16]
            if len(group) == 1:
                next_runs.append(group[0])
                continue
            target = temp / f"merge-{generation}-{start}.bin"
            _merge(group, target)
            for path in group:
                path.unlink()
            next_runs.append(target)
        runs = next_runs
        generation += 1
    final = runs[0]
    tp = fp = 0
    maximum = ap = compensation = 0.0
    for _, pos, neg in _rows(final):
        tp += pos
        fp += neg
        precision = tp / (tp + fp)
        maximum = max(maximum, 2 * tp / (positive + tp + fp))
        contribution = pos / positive * precision
        corrected = contribution - compensation
        updated = ap + corrected
        compensation = (updated - ap) - corrected
        ap = updated
    tp = fp = 0
    selected = None
    for score, pos, neg in _rows(final):
        tp += pos
        fp += neg
        f1 = 2 * tp / (positive + tp + fp)
        if abs(f1 - maximum) <= 1e-15:
            selected = (tp, fp)  # research rule: last equal-F1 threshold wins
    if selected is None:
        raise ValueError("no F1 threshold")
    tp, fp = selected
    return {"Pixel AP": ap, "F1-score": 2 * tp / (positive + tp + fp),
            "Precision": tp / (tp + fp), "Recall": tp / positive,
            "FDR": fp / (tp + fp), "FPR": fp / negative}


def evaluate_pair(model, records, device, batch_size):
    with tempfile.TemporaryDirectory(prefix="rds-pixel-") as directory:
        temp = Path(directory)
        runs = {"Baseline": [], "Proposed": []}
        positive = negative = offset = 0
        paths = [row[0] for row in records]
        for baseline, proposed in paired_maps(model, paths, device, batch_size):
            if baseline.shape != proposed.shape or baseline.ndim != 3:
                raise ValueError("paired pixel maps have different shapes")
            for i in range(len(baseline)):
                image, gt, label = records[offset + i]
                mask = mask_array(gt, baseline[i].shape)
                if bool(mask.any()) != bool(label):
                    raise ValueError(f"ground-truth label mismatch: {image}")
                positive += int(mask.sum())
                negative += int(mask.size - mask.sum())
                for method, score in (("Baseline", baseline[i]), ("Proposed", proposed[i])):
                    path = temp / f"{method}-{offset + i:06}.bin"
                    _make_run(path, score, mask)
                    runs[method].append(path)
            offset += len(baseline)
        if offset != len(records):
            raise ValueError("test image count mismatch")
        return {method: _evaluate(items, positive, negative, temp)
                for method, items in runs.items()}


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def rebuild_summary(results):
    rows = []
    for name in DATASETS:
        for path in sorted((results / name).glob("repeat_*/fold_*/metrics.csv")):
            if (path.parent / "failure.txt").exists():
                continue
            repetition = int(path.parent.parent.name.split("_")[1])
            fold = int(path.parent.name.split("_")[1])
            with path.open(newline="", encoding="utf-8") as stream:
                unit = list(csv.DictReader(stream))
            for row in unit:
                rows.append({"Dataset": name, "Model": "PatchCore",
                             "Repetition": repetition, "Fold": fold,
                             "Seed": repetition - 1, **row})
    if rows:
        write_csv(results / "summary.csv", SUMMARY_FIELDS, rows)
    else:
        (results / "summary.csv").unlink(missing_ok=True)
    return rows


def print_aggregate(rows):
    for name in DATASETS:
        for method in ("Baseline", "Proposed"):
            subset = [row for row in rows if row["Dataset"] == name and row["Method"] == method]
            if not subset:
                continue
            print(f"{name} {method}: {len(subset)} paired units")
            for metric in METRICS:
                values = np.asarray([float(row[metric]) for row in subset], dtype=np.float64)
                print(f"  {metric}: {values.mean():.4f} ± {values.std(ddof=1) if len(values) > 1 else 0.0:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "datasets.local.json")
    parser.add_argument("--gpu", type=int, default=0, help="logical CUDA device after CUDA_VISIBLE_DEVICES")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None, help="must match repetition seed (0, 1, or 2)")
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3))
    parser.add_argument("--fold", type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--full", action="store_true", help="all 3 repetitions × 5 folds")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.full and (args.repetition is not None or args.fold is not None or args.seed is not None):
        parser.error("--full cannot be combined with repetition, fold, or seed")
    units = [(r, f) for r in (1, 2, 3) for f in (1, 2, 3, 4, 5)] if args.full else [(args.repetition or 1, args.fold or 1)]
    if args.seed is not None and any(args.seed != r - 1 for r, _ in units):
        parser.error("--seed must equal repetition minus one to retain the paper split")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    processed = Path(config["processed_root"]).expanduser()
    legacy = (Path(config["legacy_fold_root"]).expanduser()
              if config.get("legacy_fold_root") else None)
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    results = ROOT / "results"
    failed = False
    for name in names:
        for repetition, fold in units:
            unit = results / name / f"repeat_{repetition}" / f"fold_{fold}"
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is unavailable")
                device = torch.device(f"cuda:{args.gpu}")
                train, records = split_for(name, processed / name, legacy, repetition, fold)
                model = fit_patchcore(train, device, args.batch_size, repetition - 1)
                metrics = evaluate_pair(model, records, device, args.batch_size)
                rows = [{"Method": method, **metrics[method]} for method in ("Baseline", "Proposed")]
                write_csv(unit / "metrics.csv", UNIT_FIELDS, rows)
                (unit / "failure.txt").unlink(missing_ok=True)
                print(f"{name} repetition {repetition} fold {fold}: {len(records)} test images")
                for row in rows:
                    print("  " + row["Method"] + ": " + ", ".join(f"{key}={row[key]:.4f}" for key in METRICS))
            except Exception as exc:
                failed = True
                unit.mkdir(parents=True, exist_ok=True)
                (unit / "metrics.csv").unlink(missing_ok=True)
                (unit / "failure.txt").write_text(f"{name} repetition {repetition} fold {fold}: {type(exc).__name__}: {exc}\n", encoding="utf-8")
                print(f"FAILED {name} repetition {repetition} fold {fold}: {type(exc).__name__}: {exc}", file=sys.stderr)
                traceback.print_exc()
    print_aggregate(rebuild_summary(results))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
