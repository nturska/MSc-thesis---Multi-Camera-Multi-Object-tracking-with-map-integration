"""
Ewaluacja MTMC na WILDTRACK.

1. Per kamera (SCT): TrackEval na 7 sekwencjach; Global ID jest wtedy tylko etykietą
   w obrębie jednej kamery.
2. Wielokamerowo (MTMC): klatki wszystkich kamer złożone w jedną sekwencję
   (kamera k zajmuje klatki k·n+1 … (k+1)·n). TrackEval szuka jednego przypisania
   ID predykcji ↔ ID osoby dla całej sekwencji, więc osoba z różnymi Global ID
   w różnych kamerach obniża IDF1 i AssA — tak liczy się wielokamerowe IDF1
   (Ristani i in., 2016). Identyfikatory osób w GT WILDTRACK są wspólne dla kamer.
3. Przejścia między kamerami: osoba pojawia się w kamerze B, będąc w poprzedniej
   klatce widziana w innej kamerze; przejście jest poprawne, gdy w B dostaje to samo
   Global ID co w kamerze, w której była widziana.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.experiment_runner import parse_trackeval_detailed
from src.wildtrack_geometry import CAMERA_NAMES

SYSTEM_DIR = Path(__file__).resolve().parent.parent
MTMC_SEQ = "WILDTRACK_MTMC"
FPS = 2

Box = tuple[float, float, float, float]
# {kamera: {klatka: [(id, box_xyxy), ...]}}
Tracks = dict[str, dict[int, list[tuple[int, Box]]]]


def load_gt(root: Path, frame_range: tuple[int, int], cameras: tuple[str, ...] = CAMERA_NAMES) -> Tracks:
    """GT z annotations_positions; klatka = token/5 + 1 (jak w Image_subsets), ID osoby + 1."""
    first, last = frame_range
    gt: Tracks = {cam: {} for cam in cameras}
    for ann in sorted((root / "annotations_positions").glob("*.json")):
        frame = int(ann.stem) // 5 + 1
        if not first <= frame <= last:
            continue
        for person in json.loads(ann.read_text(encoding="utf-8")):
            pid = int(person["personID"]) + 1
            for view in person.get("views", []):
                if view["xmin"] < 0 or view["xmax"] <= view["xmin"] or view["ymax"] <= view["ymin"]:
                    continue
                cam = cameras[int(view["viewNum"])]
                box = (float(view["xmin"]), float(view["ymin"]), float(view["xmax"]), float(view["ymax"]))
                gt[cam].setdefault(frame, []).append((pid, box))
    return gt


def rows_to_tracks(rows, camera_names: dict[int, str], frame_range: tuple[int, int]) -> Tracks:
    """Wiersze (camera_id, frame, global_id, box) → struktura Tracks."""
    first, last = frame_range
    out: Tracks = {name: {} for name in camera_names.values()}
    for camera_id, frame, gid, box in rows:
        if first <= frame <= last:
            out[camera_names[camera_id]].setdefault(frame, []).append((int(gid), tuple(map(float, box))))
    return out


def _mot(frame: int, tid: int, box: Box, gt: bool) -> str:
    x1, y1, x2, y2 = box
    tail = "1,1,1.0" if gt else "1,-1,-1,-1"
    return f"{frame},{tid},{x1:.0f},{y1:.0f},{x2 - x1:.0f},{y2 - y1:.0f},{tail}\n"


def _write_seq(gt_root: Path, trk_root: Path, seq: str, length: int, gt_lines: list[str], trk_lines: list[str]) -> None:
    seq_dir = gt_root / seq
    (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
    (seq_dir / "gt" / "gt.txt").write_text("".join(gt_lines), encoding="utf-8")
    (seq_dir / "seqinfo.ini").write_text(
        f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={FPS}\nseqLength={length}\n"
        "imWidth=1920\nimHeight=1080\nimExt=.png\n",
        encoding="utf-8",
    )
    trk_root.mkdir(parents=True, exist_ok=True)
    (trk_root / f"{seq}.txt").write_text("".join(trk_lines), encoding="utf-8")


def write_trackeval_inputs(work: Path, gt: Tracks, pred: Tracks, frame_range: tuple[int, int]) -> None:
    """work/{per_camera,mtmc}/{gt,trackers/eval/data}; klatki przenumerowane od 1."""
    first, last = frame_range
    n = last - first + 1
    stacked_gt: list[str] = []
    stacked_trk: list[str] = []
    for k, cam in enumerate(gt):
        gt_lines, trk_lines = [], []
        for frame in range(first, last + 1):
            local = frame - first + 1
            for pid, box in gt[cam].get(frame, []):
                gt_lines.append(_mot(local, pid, box, True))
                stacked_gt.append(_mot(k * n + local, pid, box, True))
            for tid, box in pred[cam].get(frame, []):
                trk_lines.append(_mot(local, tid, box, False))
                stacked_trk.append(_mot(k * n + local, tid, box, False))
        _write_seq(work / "per_camera" / "gt", work / "per_camera" / "trackers" / "eval" / "data",
                   f"WILDTRACK_{cam}", n, gt_lines, trk_lines)
    _write_seq(work / "mtmc" / "gt", work / "mtmc" / "trackers" / "eval" / "data",
               MTMC_SEQ, n * len(gt), stacked_gt, stacked_trk)


def run_trackeval(folder: Path, seqs: list[str]) -> dict[str, dict[str, float]]:
    cmd = [
        sys.executable, str(SYSTEM_DIR / "run_mot_challenge_compat.py"),
        "--BENCHMARK", "MOT17", "--SPLIT_TO_EVAL", "train",
        "--TRACKERS_TO_EVAL", "eval",
        "--GT_FOLDER", str(folder / "gt"),
        "--TRACKERS_FOLDER", str(folder / "trackers"),
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--USE_PARALLEL", "False", "--NUM_PARALLEL_CORES", "1",
        "--SKIP_SPLIT_FOL", "True",
        "--PRINT_RESULTS", "False", "--PRINT_CONFIG", "False", "--TIME_PROGRESS", "False",
        "--SEQ_INFO", *seqs,
    ]
    with open(folder / "trackeval.log", "w", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=str(SYSTEM_DIR), check=True, stdout=log, stderr=subprocess.STDOUT)
    return parse_trackeval_detailed(folder / "trackers" / "eval" / "pedestrian_detailed.csv")


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_ids(gt: Tracks, pred: Tracks, iou_threshold: float = 0.5) -> dict[str, dict[int, dict[int, int]]]:
    """{kamera: {klatka: {ID osoby: Global ID}}} — dopasowanie węgierskie przy IoU ≥ progu."""
    out: dict[str, dict[int, dict[int, int]]] = {}
    for cam, frames in gt.items():
        out[cam] = {}
        for frame, people in frames.items():
            preds = pred.get(cam, {}).get(frame, [])
            if not preds:
                continue
            iou = np.array([[_iou(g[1], p[1]) for p in preds] for g in people])
            rows, cols = linear_sum_assignment(-iou)
            out[cam][frame] = {people[r][0]: preds[c][0] for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold}
    return out


def handover_metrics(matches: dict[str, dict[int, dict[int, int]]], frame_range: tuple[int, int]) -> dict[str, float]:
    """Przejścia między kamerami, zgodność ID w jednej chwili i liczba Global ID na osobę."""
    first, last = frame_range
    cams = list(matches)
    events = correct = 0
    pairs = consistent = 0
    ids_per_person: dict[int, set[int]] = {}
    for frame in range(first, last + 1):
        now = {cam: matches[cam].get(frame, {}) for cam in cams}
        before = {cam: matches[cam].get(frame - 1, {}) for cam in cams}
        for cam in cams:
            for pid, gid in now[cam].items():
                ids_per_person.setdefault(pid, set()).add(gid)
                if frame == first or pid in before[cam]:
                    continue
                reference = [before[c][pid] for c in cams if c != cam and pid in before[c]]
                if not reference:
                    continue
                events += 1
                correct += int(gid == Counter(reference).most_common(1)[0][0])
        for i, a in enumerate(cams):
            for b in cams[i + 1:]:
                for pid in now[a].keys() & now[b].keys():
                    pairs += 1
                    consistent += int(now[a][pid] == now[b][pid])
    return {
        "handover_events": events,
        "handover_acc": round(100.0 * correct / events, 2) if events else float("nan"),
        "cross_cam_pairs": pairs,
        "cross_cam_consistency": round(100.0 * consistent / pairs, 2) if pairs else float("nan"),
        "ids_per_person": round(float(np.mean([len(v) for v in ids_per_person.values()])), 3) if ids_per_person else float("nan"),
    }


def evaluate(work: Path, gt: Tracks, pred: Tracks, frame_range: tuple[int, int]) -> dict[str, Any]:
    """Metryki per kamera (prefiks SCT_), wielokamerowe (MTMC_) i przejść między kamerami."""
    write_trackeval_inputs(work, gt, pred, frame_range)
    per_cam = run_trackeval(work / "per_camera", [f"WILDTRACK_{c}" for c in gt])
    mtmc = run_trackeval(work / "mtmc", [MTMC_SEQ])
    out: dict[str, Any] = {}
    for key in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"):
        out[f"MTMC_{key}"] = mtmc[MTMC_SEQ].get(key)
        out[f"SCT_{key}"] = per_cam["COMBINED"].get(key)
    out["MTMC_IDs"] = mtmc[MTMC_SEQ].get("IDs")
    out["GT_IDs"] = mtmc[MTMC_SEQ].get("GT_IDs")
    out.update(handover_metrics(match_ids(gt, pred), frame_range))
    return out
