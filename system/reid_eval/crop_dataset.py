"""Budowa kontrolowanego zbioru query/gallery z wycinków GT (MOT17, WILDTRACK)."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)
SYSTEM_DIR = Path(__file__).resolve().parents[1]


@dataclass
class CropSample:
    image_path: str
    bbox: tuple[int, int, int, int]  # x1,y1,x2,y2
    person_id: int
    camera_id: int
    frame_id: int


def _load_mot_gt(gt_path: Path) -> list[tuple[int, int, float, float, float, float]]:
    """Zwraca listę (frame, id, x, y, w, h) — tylko pedestrian (class 1) i flagi conf."""
    rows = []
    with open(gt_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame = int(float(parts[0]))
            pid = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls = int(float(parts[7])) if len(parts) > 7 else 1
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            if conf < 0.1 or cls not in (1, -1) or pid < 0:
                continue
            if vis >= 0 and vis < 0.1:
                continue
            rows.append((frame, pid, x, y, w, h))
    return rows


def collect_mot17_crops(
    root: Path,
    sequences: list[str],
    split: str = "train",
    *,
    min_bbox_h: int = 40,
    max_identities: int = 80,
    max_crops_per_id: int = 12,
    seed: int = 42,
) -> list[CropSample]:
    rng = random.Random(seed)
    by_id: dict[int, list[CropSample]] = {}
    # unikaj kolizji ID między sekwencjami — offset per seq
    for seq_idx, seq in enumerate(sequences):
        seq_dir = root / split / seq
        gt_path = seq_dir / "gt" / "gt.txt"
        img_dir = seq_dir / "img1"
        if not gt_path.exists() or not img_dir.is_dir():
            logger.warning("Pomijam sekwencję bez GT/img: %s", seq)
            continue
        offset = (seq_idx + 1) * 100_000
        for frame, pid, x, y, w, h in _load_mot_gt(gt_path):
            if h < min_bbox_h:
                continue
            img_path = img_dir / f"{frame:06d}.jpg"
            if not img_path.exists():
                img_path = img_dir / f"{frame:06d}.png"
            if not img_path.exists():
                continue
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            sample = CropSample(
                image_path=str(img_path),
                bbox=(x1, y1, x2, y2),
                person_id=offset + pid,
                camera_id=seq_idx,
                frame_id=frame,
            )
            by_id.setdefault(sample.person_id, []).append(sample)

    ids = [i for i, xs in by_id.items() if len(xs) >= 2]
    rng.shuffle(ids)
    ids = ids[:max_identities]
    samples: list[CropSample] = []
    for pid in ids:
        xs = by_id[pid]
        rng.shuffle(xs)
        samples.extend(xs[:max_crops_per_id])
    logger.info("MOT17 crops: %d próbek, %d tożsamości", len(samples), len(ids))
    return samples


def collect_wildtrack_crops(
    root: Path,
    cameras: list[str],
    *,
    min_bbox_h: int = 40,
    max_identities: int = 80,
    max_crops_per_id: int = 12,
    seed: int = 42,
) -> list[CropSample]:
    rng = random.Random(seed)
    ann_dir = root / "annotations_positions"
    cam_dirs = {i: root / "Image_subsets" / name for i, name in enumerate(cameras)}
    by_id: dict[int, list[CropSample]] = {}

    for ann_path in sorted(ann_dir.glob("*.json")):
        frame_token = ann_path.stem  # 00000000
        try:
            frame_id = int(frame_token)
        except ValueError:
            continue
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        for person in data:
            pid = int(person["personID"])
            for view in person.get("views", []):
                cam = int(view["viewNum"])
                xmin, ymin = int(view["xmin"]), int(view["ymin"])
                xmax, ymax = int(view["xmax"]), int(view["ymax"])
                if xmin < 0 or ymin < 0 or xmax < 0 or ymax < 0:
                    continue
                if (ymax - ymin) < min_bbox_h:
                    continue
                if cam not in cam_dirs:
                    continue
                # WILDTRACK: pliki co 5 klatek, nazwa = frame token
                img_path = cam_dirs[cam] / f"{frame_token}.png"
                if not img_path.exists():
                    img_path = cam_dirs[cam] / f"{frame_token}.jpg"
                if not img_path.exists():
                    continue
                sample = CropSample(
                    image_path=str(img_path),
                    bbox=(xmin, ymin, xmax, ymax),
                    person_id=pid,
                    camera_id=cam,
                    frame_id=frame_id,
                )
                by_id.setdefault(pid, []).append(sample)

    ids = [i for i, xs in by_id.items() if len(xs) >= 2]
    rng.shuffle(ids)
    ids = ids[:max_identities]
    samples: list[CropSample] = []
    for pid in ids:
        xs = by_id[pid]
        rng.shuffle(xs)
        samples.extend(xs[:max_crops_per_id])
    logger.info("WILDTRACK crops: %d próbek, %d tożsamości", len(samples), len(ids))
    return samples


def split_query_gallery(
    samples: list[CropSample],
    query_ratio: float = 0.3,
    seed: int = 42,
) -> tuple[list[CropSample], list[CropSample]]:
    """Dla każdej tożsamości: część query, reszta gallery (min. 1 w gallery)."""
    rng = random.Random(seed)
    by_id: dict[int, list[CropSample]] = {}
    for s in samples:
        by_id.setdefault(s.person_id, []).append(s)
    query: list[CropSample] = []
    gallery: list[CropSample] = []
    for pid, xs in by_id.items():
        rng.shuffle(xs)
        if len(xs) == 1:
            gallery.append(xs[0])
            continue
        n_q = max(1, min(len(xs) - 1, int(round(len(xs) * query_ratio))))
        query.extend(xs[:n_q])
        gallery.extend(xs[n_q:])
    return query, gallery


def load_crop_bgr(sample: CropSample) -> np.ndarray | None:
    img = cv2.imread(sample.image_path)
    if img is None:
        return None
    x1, y1, x2, y2 = sample.bbox
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def build_dataset_crops(reid_cfg: dict[str, Any], dataset: str) -> list[CropSample]:
    cb = reid_cfg.get("crop_benchmark", {})
    kwargs = dict(
        min_bbox_h=int(cb.get("min_bbox_h", 40)),
        max_identities=int(cb.get("max_identities", 80)),
        max_crops_per_id=int(cb.get("max_crops_per_id", 12)),
        seed=int(cb.get("seed", 42)),
    )
    if dataset == "mot17":
        ds = reid_cfg["datasets"]["mot17"]
        root = SYSTEM_DIR / ds["root"]
        return collect_mot17_crops(root, list(ds["sequences"]), split=ds.get("split", "train"), **kwargs)
    if dataset == "wildtrack":
        ds = reid_cfg["datasets"]["wildtrack"]
        root = SYSTEM_DIR / ds["root"]
        return collect_wildtrack_crops(root, list(ds.get("cameras", [f"C{i}" for i in range(1, 8)])), **kwargs)
    raise ValueError(f"Nieznany dataset: {dataset}")
