#!/usr/bin/env python3
"""
Przykłady działania i błędów na zakresie oceny WILDTRACK.

Nie uruchamia detekcji. Odtwarza zapisany strumień, porównuje go z GT i wybiera
po jednym czytelnym kadrze (albo pasku klatek) dla każdego typu błędu.

Wymaga results/mtmc/cache/final_eval/observations.pkl oraz kadrów
data/WILDTRACK/Image_subsets (na serwerze, na którym liczono ekstrakcję).

    python run_mtmc_figures.py
    python run_mtmc_figures.py --check
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl-"))

import cv2
import numpy as np
import yaml

SYSTEM_DIR = Path(__file__).resolve().parent
ROOT = SYSTEM_DIR.parent
OUT_DIR = SYSTEM_DIR / "results" / "mtmc" / "figures"
THESIS_DIR = ROOT / "rysunki"

import sys

sys.path.insert(0, str(SYSTEM_DIR))

from run_mtmc_ablation import frame_range, load_protocol, load_stream  # noqa: E402
from src.mtmc_association import associate_stream  # noqa: E402
from src.mtmc_eval import _iou, load_gt, match_ids, rows_to_tracks  # noqa: E402
from src.wildtrack_geometry import position_to_world  # noqa: E402

IMG_W, IMG_H = 1920, 1080
RED = (40, 40, 220)
BLUE = (200, 90, 20)
GREEN = (40, 150, 40)
GRAY = (170, 170, 170)
WHITE = (255, 255, 255)


@dataclass
class Hit:
    cam: str
    cam_id: int
    frame: int
    pid: int
    gid: int
    gt_box: tuple[float, float, float, float]
    det_box: tuple[float, float, float, float]
    local_id: int | None
    bev: tuple[float, float] | None
    gt_xy: tuple[float, float] | None

    def key(self) -> tuple[str, int, int]:
        return self.cam, self.frame, self.pid


def box_h(box: tuple[float, float, float, float]) -> float:
    return float(box[3] - box[1])


def box_key(box: tuple[float, ...]) -> tuple[int, int, int, int]:
    return tuple(int(round(float(v))) for v in box)


def readable(box: tuple[float, float, float, float], overlaps: int) -> float:
    height = box_h(box)
    if height < 80:
        return -1.0
    x1, y1, x2, y2 = box
    edge = 0.55 if x1 < 20 or y1 < 20 or x2 > IMG_W - 20 or y2 > IMG_H - 20 else 1.0
    return height * edge / (1.0 + 0.4 * overlaps)


def overlaps(boxes: list[tuple[float, float, float, float]], box: tuple[float, float, float, float]) -> int:
    return sum(1 for other in boxes if other != box and _iou(box, other) >= 0.15)


def load_world(root: Path, rng: tuple[int, int]) -> dict[tuple[int, int], tuple[float, float]]:
    first, last = rng
    out: dict[tuple[int, int], tuple[float, float]] = {}
    for ann in sorted((root / "annotations_positions").glob("*.json")):
        frame = int(ann.stem) // 5 + 1
        if not first <= frame <= last:
            continue
        for person in json.loads(ann.read_text(encoding="utf-8")):
            out[(frame, int(person["personID"]) + 1)] = position_to_world(int(person["positionID"]))
    return out


def index_observations(stream: dict[str, Any]) -> dict[tuple[int, int, tuple[int, int, int, int]], dict[str, Any]]:
    out = {}
    for frame in stream["frames"]:
        for obs in frame["observations"]:
            out[(int(obs["camera_id"]), int(frame["frame_idx"]), box_key(obs["box"]))] = obs
    return out


def build_hits(matches, gt, pred, obs_index, world, id_to_name: dict[int, str]) -> list[Hit]:
    name_to_id = {name: cid for cid, name in id_to_name.items()}
    hits: list[Hit] = []
    for cam, frames in matches.items():
        cam_id = name_to_id[cam]
        for frame, mapping in frames.items():
            gt_boxes = {pid: box for pid, box in gt[cam].get(frame, [])}
            for pid, gid in mapping.items():
                gt_box = gt_boxes.get(pid)
                if gt_box is None:
                    continue
                cands = [box for g, box in pred.get(cam, {}).get(frame, []) if g == gid]
                if not cands:
                    continue
                det_box = max(cands, key=lambda box: _iou(gt_box, box))
                obs = obs_index.get((cam_id, frame, box_key(det_box)))
                bev = tuple(obs["bev"]) if obs is not None else None
                local_id = int(obs["local_track_id"]) if obs is not None else None
                hits.append(Hit(cam, cam_id, frame, pid, int(gid), tuple(gt_box), tuple(det_box),
                                local_id, bev, world.get((frame, pid))))
    return hits


def pred_boxes(pred, cam: str, frame: int) -> list[tuple[float, float, float, float]]:
    return [box for _, box in pred.get(cam, {}).get(frame, [])]


def score_hit(hit: Hit, pred) -> float:
    return readable(hit.det_box, overlaps(pred_boxes(pred, hit.cam, hit.frame), hit.det_box))


def _best(cands: list[tuple[float, Any]], limit: int = 3) -> list[Any]:
    ranked = [item for score, item in sorted(cands, key=lambda pair: -pair[0]) if score > 0]
    return ranked[:limit]


def find_handovers(hits: list[Hit], pred) -> tuple[list, list]:
    present: dict[int, dict[str, dict[int, Hit]]] = defaultdict(dict)
    for hit in hits:
        present[hit.frame].setdefault(hit.cam, {})[hit.pid] = hit
    good, bad = [], []
    frames = sorted(present)
    for frame in frames:
        if frame - 1 not in present:
            continue
        now, before = present[frame], present[frame - 1]
        for cam, people in now.items():
            for pid, hit in people.items():
                if pid in before.get(cam, {}):
                    continue
                refs = [before[other][pid] for other in before if other != cam and pid in before[other]]
                if not refs:
                    continue
                ref = max(refs, key=lambda item: box_h(item.det_box))
                score = min(score_hit(hit, pred), score_hit(ref, pred))
                (good if hit.gid == ref.gid else bad).append((score, {"before": ref, "after": hit}))
    return _best(good), _best(bad)


def find_gaps(hits: list[Hit], pred) -> tuple[list, list]:
    kept, lost = [], []
    groups: dict[tuple[str, int], list[Hit]] = defaultdict(list)
    for hit in hits:
        groups[(hit.cam, hit.pid)].append(hit)
    for seq in groups.values():
        seq.sort(key=lambda item: item.frame)
        for left, right in zip(seq, seq[1:]):
            gap = right.frame - left.frame
            if not 4 <= gap <= 30:
                continue
            score = min(score_hit(left, pred), score_hit(right, pred))
            item = {"before": left, "after": right, "gap": gap}
            (kept if left.gid == right.gid else lost).append((score, item))
    return _best(kept), _best(lost)


def find_local_breaks(hits: list[Hit], pred) -> list:
    found = []
    groups: dict[tuple[str, int], list[Hit]] = defaultdict(list)
    for hit in hits:
        groups[(hit.cam, hit.pid)].append(hit)
    for seq in groups.values():
        seq.sort(key=lambda item: item.frame)
        for left, right in zip(seq, seq[1:]):
            if left.local_id is None or right.local_id is None or left.local_id == right.local_id:
                continue
            gap = right.frame - left.frame
            if not 2 <= gap <= 20:
                continue
            score = min(score_hit(left, pred), score_hit(right, pred))
            found.append((score, {"before": left, "after": right, "gap": gap}))
    return _best(found)


def find_split(hits: list[Hit], pred) -> list:
    by_pid: dict[int, list[Hit]] = defaultdict(list)
    for hit in hits:
        by_pid[hit.pid].append(hit)
    found = []
    for pid, seq in by_pid.items():
        gids = {hit.gid for hit in seq}
        if len(gids) < 3:
            continue
        by_cam: dict[str, list[Hit]] = defaultdict(list)
        for hit in seq:
            by_cam[hit.cam].append(hit)
        cam, frames = max(by_cam.items(), key=lambda item: len({h.gid for h in item[1]}))
        frames.sort(key=lambda item: item.frame)
        changes = [frames[0]]
        for prev, cur in zip(frames, frames[1:]):
            if cur.gid != prev.gid:
                changes.append(cur)
        changes = [hit for hit in changes if score_hit(hit, pred) > 0][:4]
        if len(changes) < 2:
            continue
        score = min(score_hit(hit, pred) for hit in changes) + 20 * len(gids)
        found.append((score, {"pid": pid, "cam": cam, "frames": changes, "n_gid": len(gids)}))
    return _best(found)


def find_merges(hits: list[Hit], pred) -> list:
    groups: dict[tuple[int, int], list[Hit]] = defaultdict(list)
    for hit in hits:
        groups[(hit.frame, hit.gid)].append(hit)
    found = []
    for (frame, gid), group in groups.items():
        chosen: list[Hit] = []
        seen: set[int] = set()
        for hit in sorted(group, key=lambda item: -box_h(item.det_box)):
            if hit.pid in seen:
                continue
            seen.add(hit.pid)
            chosen.append(hit)
            if len(chosen) == 2:
                break
        if len(chosen) < 2 or chosen[0].cam == chosen[1].cam:
            continue
        score = min(score_hit(chosen[0], pred), score_hit(chosen[1], pred))
        found.append((score, {"frame": frame, "gid": gid, "a": chosen[0], "b": chosen[1]}))
    return _best(found)


def find_projection(hits: list[Hit], gt, pred) -> list:
    found = []
    for hit in hits:
        if hit.bev is None or hit.gt_xy is None:
            continue
        others = [box for pid, box in gt[hit.cam].get(hit.frame, []) if pid != hit.pid and _iou(box, hit.gt_box) >= 0.2]
        if not others:
            continue
        error = float(math.hypot(hit.bev[0] - hit.gt_xy[0], hit.bev[1] - hit.gt_xy[1]))
        score = score_hit(hit, pred)
        if score < 0 or error < 40:
            continue
        found.append((score + error, {"hit": hit, "error_cm": error}))
    return _best(found)


def _aligned(reid_hits: list[Hit], bev_hits: list[Hit]) -> dict[tuple[str, int, int], tuple[Hit, Hit]]:
    bev = {hit.key(): hit for hit in bev_hits}
    return {hit.key(): (hit, bev[hit.key()]) for hit in reid_hits if hit.key() in bev}


def find_contrasts(reid_hits: list[Hit], bev_hits: list[Hit], pred_bev) -> tuple[list, list]:
    aligned = _aligned(reid_hits, bev_hits)
    by_frame: dict[int, list[tuple[Hit, Hit]]] = defaultdict(list)
    for reid_hit, bev_hit in aligned.values():
        by_frame[reid_hit.frame].append((reid_hit, bev_hit))
    rejects, splits = [], []
    for group in by_frame.values():
        for (reid_a, bev_a), (reid_b, bev_b) in itertools.combinations(group, 2):
            if reid_a.pid == reid_b.pid or reid_a.cam == reid_b.cam:
                continue
            score = min(score_hit(bev_a, pred_bev), score_hit(bev_b, pred_bev))
            item = {"a": bev_a, "b": bev_b, "reid_a": reid_a.gid, "reid_b": reid_b.gid,
                    "bev_a": bev_a.gid, "bev_b": bev_b.gid}
            if reid_a.gid == reid_b.gid and bev_a.gid != bev_b.gid:
                rejects.append((score, item))
            elif bev_a.gid == bev_b.gid and reid_a.gid != reid_b.gid:
                splits.append((score, item))
    return _best(rejects), _best(splits)


def _text(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float = 0.7) -> None:
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_boxes(img: np.ndarray, drawings: list[dict[str, Any]]) -> np.ndarray:
    out = img.copy()
    for item in drawings:
        x1, y1, x2, y2 = (int(v) for v in item["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), item["color"], item.get("thick", 2))
        _text(out, item["text"], x1, max(24, y1 - 8), item["color"])
    return out


def crop_around(img: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    height, width = img.shape[:2]
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    pad = max(50, int(0.9 * max(x2 - x1, y2 - y1)))
    xa, ya = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    xb, yb = min(width, int(x2 + pad)), min(height, int(y2 + pad))
    if xb - xa < 0.45 * width or yb - ya < 0.45 * height:
        return img[ya:yb, xa:xb]
    return img


def banner(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.zeros((42, img.shape[1], 3), dtype=np.uint8)
    scale = 0.62
    while scale > 0.4 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > img.shape[1] - 16:
        scale -= 0.04
    _text(bar, text, 8, 28, WHITE, scale)
    return np.vstack([bar, img])


def panel(image_root: Path, cam: str, frame: int, drawings: list[dict[str, Any]],
          focus: list[tuple[float, float, float, float]], title: str) -> np.ndarray | None:
    path = image_root / "Image_subsets" / cam / f"{(frame - 1) * 5:08d}.png"
    img = cv2.imread(str(path))
    if img is None:
        logging.warning("Brak kadru %s", path)
        return None
    drawn = draw_boxes(img, drawings)
    cropped = crop_around(drawn, focus)
    tiled = cv2.resize(cropped, (560, int(560 * cropped.shape[0] / cropped.shape[1])))
    return banner(tiled, title)


def drawings_for(pred, cam: str, frame: int, highlights: dict[tuple[float, float, float, float], tuple[tuple[int, int, int], str]]) -> list[dict[str, Any]]:
    items = []
    for _gid, box in pred.get(cam, {}).get(frame, []):
        color, text = GRAY, ""
        for key, style in highlights.items():
            if _iou(box, key) >= 0.9:
                color, text = style
                break
        items.append({"box": box, "color": color, "text": text, "thick": 4 if text else 1})
    return items


def two_frames(image_root, pred, left: Hit, right: Hit, path: Path, left_title: str, right_title: str) -> bool:
    tiles = []
    for hit, title in ((left, left_title), (right, right_title)):
        focus = {hit.det_box: (RED, f"GT {hit.pid}  ID {hit.gid}")}
        tile = panel(image_root, hit.cam, hit.frame, drawings_for(pred, hit.cam, hit.frame, focus), [hit.det_box], title)
        if tile is None:
            return False
        tiles.append(tile)
    height = min(tile.shape[0] for tile in tiles)
    tiles = [tile[:height] for tile in tiles]
    cv2.imwrite(str(path), np.hstack(tiles))
    return True


def multi_frames(image_root, pred, frames: list[Hit], path: Path) -> bool:
    tiles = []
    for hit in frames:
        focus = {hit.det_box: (RED, f"GT {hit.pid}  ID {hit.gid}")}
        title = f"{hit.cam}, kl. {hit.frame}    GT {hit.pid}, ID {hit.gid}"
        tile = panel(image_root, hit.cam, hit.frame, drawings_for(pred, hit.cam, hit.frame, focus), [hit.det_box], title)
        if tile is None:
            return False
        tiles.append(tile)
    height = min(tile.shape[0] for tile in tiles)
    cv2.imwrite(str(path), np.hstack([tile[:height] for tile in tiles]))
    return True


def merge_frame(image_root, pred, item: dict[str, Any], path: Path) -> bool:
    tiles = []
    for hit, color in ((item["a"], RED), (item["b"], BLUE)):
        focus = {hit.det_box: (color, f"GT {hit.pid}  ID {hit.gid}")}
        title = f"{hit.cam}, kl. {hit.frame}    GT {hit.pid}, ID {hit.gid}"
        tile = panel(image_root, hit.cam, hit.frame, drawings_for(pred, hit.cam, hit.frame, focus), [hit.det_box], title)
        if tile is None:
            return False
        tiles.append(tile)
    height = min(tile.shape[0] for tile in tiles)
    cv2.imwrite(str(path), np.hstack([tile[:height] for tile in tiles]))
    return True


def contrast_frame(image_root, pred_reid, pred_bev, item: dict[str, Any], path: Path) -> bool:
    rows = []
    for label, pred, key_a, key_b in (
        ("Re-ID", pred_reid, "reid_a", "reid_b"),
        ("BEV", pred_bev, "bev_a", "bev_b"),
    ):
        tiles = []
        for hit, gid in ((item["a"], item[key_a]), (item["b"], item[key_b])):
            color = RED if hit is item["a"] else BLUE
            focus = {hit.det_box: (color, f"GT {hit.pid}  ID {gid}")}
            title = f"{label}, {hit.cam}, kl. {hit.frame}    GT {hit.pid}, ID {gid}"
            tile = panel(image_root, hit.cam, hit.frame, drawings_for(pred, hit.cam, hit.frame, focus), [hit.det_box], title)
            if tile is None:
                return False
            tiles.append(tile)
        height = min(tile.shape[0] for tile in tiles)
        rows.append(np.hstack([tile[:height] for tile in tiles]))
    width = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        if row.shape[1] == width:
            padded.append(row)
            continue
        canvas = np.zeros((row.shape[0], width, 3), dtype=np.uint8)
        canvas[:, :row.shape[1]] = row
        padded.append(canvas)
    cv2.imwrite(str(path), np.vstack(padded))
    return True


def projection_figure(image_root, pred, item: dict[str, Any], roi: dict[str, float], path: Path) -> bool:
    import matplotlib.pyplot as plt

    hit: Hit = item["hit"]
    focus = {hit.det_box: (RED, f"GT {hit.pid}"), hit.gt_box: (GREEN, "GT ramka")}
    tile = panel(image_root, hit.cam, hit.frame, drawings_for(pred, hit.cam, hit.frame, focus), [hit.det_box], f"{hit.cam}, kl. {hit.frame}    GT {hit.pid}")
    if tile is None or hit.bev is None or hit.gt_xy is None:
        return False
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.add_patch(plt.Rectangle((roi["x_min"], roi["y_min"]), roi["x_max"] - roi["x_min"], roi["y_max"] - roi["y_min"],
                               fill=False, ls="--", lw=0.8, color="gray"))
    ax.scatter([hit.gt_xy[0]], [hit.gt_xy[1]], c="#2ca02c", s=40, label="pozycja GT", zorder=3)
    ax.scatter([hit.bev[0]], [hit.bev[1]], c="#d62728", s=40, label="rzut detekcji", zorder=3)
    ax.plot([hit.gt_xy[0], hit.bev[0]], [hit.gt_xy[1], hit.bev[1]], color="#d62728", lw=1)
    pad = 250
    xs = [hit.gt_xy[0], hit.bev[0]]
    ys = [hit.gt_xy[1], hit.bev[1]]
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".map.png"), dpi=140)
    plt.close(fig)
    plan = cv2.imread(str(path.with_suffix(".map.png")))
    if plan is None:
        return False
    plan = cv2.resize(plan, (tile.shape[1], tile.shape[0]))
    cv2.imwrite(str(path), np.hstack([tile, plan]))
    path.with_suffix(".map.png").unlink(missing_ok=True)
    return True


def timeline_figure(hits: list[Hit], path: Path) -> dict[str, Any] | None:
    import matplotlib.pyplot as plt

    by_pid: dict[int, list[Hit]] = defaultdict(list)
    for hit in hits:
        by_pid[hit.pid].append(hit)
    ranked = sorted(by_pid, key=lambda pid: -len({hit.gid for hit in by_pid[pid]}))[:8]
    if not ranked:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.6))
    summary = []
    for row, pid in enumerate(ranked):
        frames = sorted(by_pid[pid], key=lambda hit: hit.frame)
        majority: dict[int, int] = {}
        votes: dict[int, list[int]] = defaultdict(list)
        for hit in frames:
            votes[hit.frame].append(hit.gid)
        for frame, gids in votes.items():
            majority[frame] = max(set(gids), key=gids.count)
        ordered = sorted(majority)
        start = ordered[0]
        current = majority[start]
        for prev, frame in zip(ordered, ordered[1:] + [ordered[-1] + 1]):
            if frame == ordered[-1] + 1 or majority.get(frame, current) != current or frame > prev + 1:
                ax.barh(row, prev - start + 1, left=start, height=0.55, color=plt.get_cmap("tab20")(current % 20))
                if prev - start >= 12:
                    ax.text(start + (prev - start) / 2, row, str(current), ha="center", va="center", fontsize=7, color="white")
                if frame == ordered[-1] + 1:
                    break
                start, current = frame, majority[frame]
        summary.append({"pid": pid, "n_gid": len({hit.gid for hit in frames})})
    ax.set_yticks(range(len(ranked)), [f"GT {pid}" for pid in ranked])
    ax.set_xlabel("Numer klatki")
    ax.set_xlim(201, 400)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"people": summary}


def _pl(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def write_tex(blocks: list[str], path: Path) -> None:
    path.write_text("\n".join(blocks) + "\n", encoding="utf-8")


def figure_tex(label: str, filename: str, caption: str) -> str:
    return "\n".join([
        r"\begin{figure}[htbp]",
        r"  \centering",
        rf"  \includegraphics[width=\textwidth]{{{filename}}}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"\end{figure}",
        "",
    ])


def plain_hit(hit: Hit) -> dict[str, Any]:
    return {"cam": hit.cam, "frame": hit.frame, "pid": hit.pid, "gid": hit.gid,
            "local_id": hit.local_id, "box_h": round(box_h(hit.det_box), 1)}


def run(protocol: dict[str, Any]) -> int:
    dump = SYSTEM_DIR / "results/mtmc/cache/final_eval/observations.pkl"
    if not dump.is_file():
        raise SystemExit(
            f"[ERROR] Brak {dump}.\n"
            "Ten plik jest w .gitignore i leży na serwerze, na którym liczono ekstrakcję.\n"
            "Na serwerze, w katalogu system/:\n"
            "    python run_mtmc_figures.py"
        )
    stream, _manifest = load_stream("final_eval", smoke=False)
    rng = frame_range(protocol, "final_eval", None)
    image_root = SYSTEM_DIR / protocol["data_root"]
    selected_path = SYSTEM_DIR / "results/mtmc/tuning/selected.yaml"
    selected = yaml.safe_load(selected_path.read_text(encoding="utf-8"))
    fixed = protocol["association_fixed"]
    params = {
        "bev": {**fixed, **selected["modes"]["bev"]["params"], "max_speed": 0.0},
        "reid": {**fixed, **selected["modes"]["reid"]["params"], "max_speed": 0.0},
        "reid_bev": {**fixed, **selected["modes"]["reid_bev"]["params"], "max_speed": 0.0},
    }
    logging.info("Asocjacja bev / reid / reid_bev, klatki %s", rng)
    associated = {}
    for mode, mode_params in params.items():
        rows = associate_stream(stream["frames"], mode, mode_params, roi=protocol["roi"])
        names = {cam["id"]: cam["name"] for cam in stream["cameras"]}
        pred = rows_to_tracks(rows, names, rng)
        associated[mode] = {"rows": rows, "pred": pred, "names": names}
    gt = load_gt(image_root, rng)
    world = load_world(image_root, rng)
    obs_index = index_observations(stream)
    hits = {}
    for mode, pack in associated.items():
        matches = match_ids(gt, pack["pred"])
        hits[mode] = build_hits(matches, gt, pack["pred"], obs_index, world, pack["names"])
        logging.info("  %s: %d dopasowanych ramek", mode, len(hits[mode]))

    pred = associated["bev"]["pred"]
    bev_hits = hits["bev"]
    good, bad = find_handovers(bev_hits, pred)
    kept, lost = find_gaps(bev_hits, pred)
    local = find_local_breaks(bev_hits, pred)
    splits = find_split(bev_hits, pred)
    merges = find_merges(bev_hits, pred)
    projections = find_projection(bev_hits, gt, pred)
    rejects, reid_splits = find_contrasts(hits["reid"], bev_hits, pred)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"frame_range": list(rng), "mode": "bev", "max_speed": 0.0, "examples": {}}
    blocks: list[str] = []

    def publish(name: str, ok: bool, caption: str, record: dict[str, Any]) -> None:
        if not ok:
            logging.warning("Pominięto %s", name)
            return
        src = OUT_DIR / name
        shutil.copyfile(src, THESIS_DIR / name)
        manifest["examples"][name] = record
        blocks.append(figure_tex("fig:" + Path(name).stem, name, caption))

    common = ("Konfiguracja: BEV bez Re-ID w~asocjacji globalnej, $v_{\\max} = 0$, klatki 201--400. "
              "Identyfikatory są w~pasku nad kadrem. Źródło: opracowanie własne.")
    if good:
        item = good[0]
        name = "przyklad_przejscie_poprawne.png"
        ok = two_frames(image_root, pred, item["before"], item["after"], OUT_DIR / name,
                        f"{item['before'].cam}, kl. {item['before'].frame}    GT {item['before'].pid}, ID {item['before'].gid}",
                        f"{item['after'].cam}, kl. {item['after'].frame}    GT {item['after'].pid}, ID {item['after'].gid}")
        publish(name, ok, (
            f"Poprawne przejście osoby GT {item['after'].pid}. W~kamerze {item['before'].cam} "
            f"(klatka {item['before'].frame}) i~w~kamerze {item['after'].cam} "
            f"(klatka {item['after'].frame}) ma ten sam Global ID {item['after'].gid}. {common}"
        ), {"before": plain_hit(item["before"]), "after": plain_hit(item["after"])})
    if bad:
        item = bad[0]
        name = "przyklad_przejscie_bledne.png"
        ok = two_frames(image_root, pred, item["before"], item["after"], OUT_DIR / name,
                        f"{item['before'].cam}, kl. {item['before'].frame}    GT {item['before'].pid}, ID {item['before'].gid}",
                        f"{item['after'].cam}, kl. {item['after'].frame}    GT {item['after'].pid}, ID {item['after'].gid}")
        publish(name, ok, (
            f"Błędne przejście osoby GT {item['after'].pid}. W~kamerze {item['before'].cam} "
            f"(klatka {item['before'].frame}) ma Global ID {item['before'].gid}, a~w~kamerze "
            f"{item['after'].cam} (klatka {item['after'].frame}) Global ID {item['after'].gid}. {common}"
        ), {"before": plain_hit(item["before"]), "after": plain_hit(item["after"])})
    if kept:
        item = kept[0]
        name = "przyklad_powrot_to_samo_id.png"
        ok = two_frames(image_root, pred, item["before"], item["after"], OUT_DIR / name,
                        f"{item['before'].cam}, kl. {item['before'].frame}    GT {item['before'].pid}, ID {item['before'].gid}",
                        f"{item['after'].cam}, kl. {item['after'].frame}    GT {item['after'].pid}, ID {item['after'].gid}")
        publish(name, ok, (
            f"Powrót osoby GT {item['after'].pid} w~kamerze {item['after'].cam} po {item['gap']} klatkach "
            f"nieobecności. Global ID {item['after'].gid} zostaje ten sam. {common}"
        ), {"gap": item["gap"], "before": plain_hit(item["before"]), "after": plain_hit(item["after"])})
    if lost:
        item = lost[0]
        name = "przyklad_powrot_nowe_id.png"
        ok = two_frames(image_root, pred, item["before"], item["after"], OUT_DIR / name,
                        f"{item['before'].cam}, kl. {item['before'].frame}    GT {item['before'].pid}, ID {item['before'].gid}, tor {item['before'].local_id}",
                        f"{item['after'].cam}, kl. {item['after'].frame}    GT {item['after'].pid}, ID {item['after'].gid}, tor {item['after'].local_id}")
        same_local = bool(local) and local[0]["before"].key() == item["before"].key() and local[0]["after"].key() == item["after"].key()
        local_note = (
            f" To jednocześnie zmiana toru lokalnego po przerwie, z~{item['before'].local_id} "
            f"na {item['after'].local_id}."
            if same_local else ""
        )
        publish(name, ok, (
            f"Powrót osoby GT {item['after'].pid} w~kamerze {item['after'].cam} po {item['gap']} klatkach "
            f"nieobecności (klatki {item['before'].frame} i~{item['after'].frame}). Global ID zmienia się "
            f"z~{item['before'].gid} na {item['after'].gid}, a~tor lokalny z~{item['before'].local_id} "
            f"na {item['after'].local_id}.{local_note} {common}"
        ), {"gap": item["gap"], "before": plain_hit(item["before"]), "after": plain_hit(item["after"])})
    if splits:
        item = splits[0]
        name = "przyklad_podzial_id.png"
        ok = multi_frames(image_root, pred, item["frames"], OUT_DIR / name)
        gids = ", ".join(str(hit.gid) for hit in item["frames"])
        publish(name, ok, (
            f"Osoba GT {item['pid']} w~kamerze {item['cam']} otrzymuje w~pokazanych klatkach Global ID {gids}. "
            f"W~całym zakresie oceny ma {item['n_gid']} różnych Global ID. {common}"
        ), {"pid": item["pid"], "n_gid": item["n_gid"], "frames": [plain_hit(hit) for hit in item["frames"]]})
    if merges:
        item = merges[0]
        name = "przyklad_scalenie_id.png"
        ok = merge_frame(image_root, pred, item, OUT_DIR / name)
        publish(name, ok, (
            f"Dwie osoby, GT {item['a'].pid} w~kamerze {item['a'].cam} i~GT {item['b'].pid} "
            f"w~kamerze {item['b'].cam}, mają w~klatce {item['frame']} ten sam Global ID {item['gid']}. {common}"
        ), {"gid": item["gid"], "a": plain_hit(item["a"]), "b": plain_hit(item["b"])})
    if local and not (lost and local[0]["before"].key() == lost[0]["before"].key() and local[0]["after"].key() == lost[0]["after"].key()):
        item = local[0]
        name = "przyklad_tracker_lokalny.png"
        ok = two_frames(image_root, pred, item["before"], item["after"], OUT_DIR / name,
                        f"{item['before'].cam}  kl. {item['before'].frame}  tor {item['before'].local_id}",
                        f"{item['after'].cam}  kl. {item['after'].frame}  tor {item['after'].local_id}")
        publish(name, ok, (
            f"Lokalny tracker w~kamerze {item['after'].cam} gubi osobę GT {item['after'].pid}: "
            f"po {item['gap']} klatkach tor {item['before'].local_id} przechodzi w~tor {item['after'].local_id}. "
            f"Global ID: {item['before'].gid} i~{item['after'].gid}. {common}"
        ), {"gap": item["gap"], "before": plain_hit(item["before"]), "after": plain_hit(item["after"])})
    if projections:
        item = projections[0]
        name = "przyklad_blad_rzutu.png"
        ok = projection_figure(image_root, pred, item, protocol["roi"], OUT_DIR / name)
        publish(name, ok, (
            f"Rzut osoby GT {item['hit'].pid} w~kamerze {item['hit'].cam}, klatka {item['hit'].frame}, "
            f"przy nachodzeniu jej ramki GT na inną osobę. "
            f"Odległość rzutu detekcji od pozycji GT na planie wynosi {_pl(item['error_cm'])}~cm. "
            f"Zielony punkt -- pozycja GT, czerwony -- rzut dolnej krawędzi detekcji. {common}"
        ), {"error_cm": round(item["error_cm"], 1), "hit": plain_hit(item["hit"])})
    if rejects:
        item = rejects[0]
        name = "przyklad_bev_odrzuca.png"
        ok = contrast_frame(image_root, associated["reid"]["pred"], pred, item, OUT_DIR / name)
        publish(name, ok, (
            f"Klatka {item['a'].frame}: osoby GT {item['a'].pid} i~GT {item['b'].pid} dostają od samego Re-ID "
            f"wspólny Global ID {item['reid_a']}, a~BEV nadaje im ID {item['bev_a']} i~{item['bev_b']}. "
            f"Górny rząd -- Re-ID bez BEV w~asocjacji, dolny -- BEV bez Re-ID w~asocjacji, $v_{{\\max}} = 0$. "
            f"Źródło: opracowanie własne."
        ), {"frame": item["a"].frame, "a": plain_hit(item["a"]), "b": plain_hit(item["b"]),
            "reid": [item["reid_a"], item["reid_b"]], "bev": [item["bev_a"], item["bev_b"]]})
    if reid_splits:
        item = reid_splits[0]
        name = "przyklad_reid_rozdziela.png"
        ok = contrast_frame(image_root, associated["reid"]["pred"], pred, item, OUT_DIR / name)
        same_merge = bool(merges) and merges[0]["frame"] == item["a"].frame and {merges[0]["a"].pid, merges[0]["b"].pid} == {item["a"].pid, item["b"].pid}
        same_note = " To ta sama chwila co na rysunku~\\ref{fig:przyklad_scalenie_id}." if same_merge else ""
        publish(name, ok, (
            f"Klatka {item['a'].frame}: osoby GT {item['a'].pid} i~GT {item['b'].pid} mają przy samym BEV "
            f"wspólny Global ID {item['bev_a']}, a~sam Re-ID nadaje im ID {item['reid_a']} i~{item['reid_b']}.{same_note} "
            f"Górny rząd -- Re-ID bez BEV w~asocjacji, dolny -- BEV bez Re-ID w~asocjacji, $v_{{\\max}} = 0$. "
            f"Źródło: opracowanie własne."
        ), {"frame": item["a"].frame, "a": plain_hit(item["a"]), "b": plain_hit(item["b"]),
            "reid": [item["reid_a"], item["reid_b"]], "bev": [item["bev_a"], item["bev_b"]]})

    timeline = timeline_figure(bev_hits, OUT_DIR / "przyklad_os_czasu.png")
    if timeline is not None:
        shutil.copyfile(OUT_DIR / "przyklad_os_czasu.png", THESIS_DIR / "przyklad_os_czasu.png")
        people = ", ".join(f"GT {row['pid']} ({row['n_gid']})" for row in timeline["people"])
        blocks.append(figure_tex(
            "fig:przyklad_os_czasu", "przyklad_os_czasu.png",
            "Oś czasu Global ID dla ośmiu osób GT o~największej liczbie identyfikatorów na zakresie oceny "
            f"({people}). Kolor i~liczba na odcinku to Global ID w~danej klatce. Konfiguracja: BEV bez Re-ID "
            "w~asocjacji globalnej, $v_{\\max} = 0$. Źródło: opracowanie własne.",
        ))
        manifest["examples"]["przyklad_os_czasu.png"] = timeline

    (OUT_DIR / "examples_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_tex(blocks, OUT_DIR / "examples_figures.tex")
    logging.info("Zapisano %d rysunków w %s", len(manifest["examples"]), OUT_DIR)
    return 0


def check() -> int:
    """Syntetyczny ranking, bez kadrów i bez strumienia z serwera."""
    pred = {"C1": {10: [(1, (100, 100, 180, 320))], 11: [(1, (100, 100, 180, 320))]},
            "C2": {11: [(1, (200, 80, 280, 300)), (7, (400, 80, 480, 300))]}}
    def hit(cam, frame, pid, gid, box, local_id=1):
        return Hit(cam, 1, frame, pid, gid, box, box, local_id, (0.0, 0.0), (10.0, 10.0))
    box_a = (100, 100, 180, 320)
    box_b = (200, 80, 280, 300)
    hits = [
        hit("C1", 10, 4, 1, box_a),
        hit("C2", 11, 4, 1, box_b),
        hit("C1", 20, 8, 3, box_a, 5),
        hit("C1", 26, 8, 9, box_a, 6),
    ]
    good, bad = find_handovers(hits, pred)
    assert good and good[0]["after"].pid == 4 and good[0]["after"].gid == 1
    kept, lost = find_gaps(hits, pred)
    assert lost and lost[0]["after"].pid == 8 and lost[0]["gap"] == 6
    assert not kept
    print("check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Przykłady działania i błędów MTMC")
    parser.add_argument("--check", action="store_true", help="Test rankingu na danych syntetycznych")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if args.check:
        return check()
    return run(load_protocol())


if __name__ == "__main__":
    raise SystemExit(main())
