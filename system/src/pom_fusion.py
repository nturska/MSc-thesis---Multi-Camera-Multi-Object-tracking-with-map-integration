"""
Heurystyczna walidacja detekcji YOLO/RT-DETR względem maski pierwszego planu MOG2.

To NIE jest pełny probabilistyczny POM (brak siatki X_k, P(X|B), mean-field).
Porównujemy:
  A — binarną maskę prostokątów detektora,
  B — binarną maskę ruchu MOG2,
i na tej podstawie weryfikujemy / obniżamy wiarygodność nowych detekcji.

Zachowana nazwa pliku `pom_fusion.py` dla kompatybilności importów; semantyka: motion-mask consistency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass
class MotionValidationResult:
    """Wynik walidacji pojedynczej detekcji."""

    foreground_ratio: float
    bottom_ratio: float
    symmetric_difference_ratio: float
    motion_status: str
    validated: bool
    soft_penalty_confidence: float = 0.0
    soft_penalty_global: float = 0.0
    confidence_adjusted: float | None = None


@dataclass
class FrameValidationStats:
    n_before: int = 0
    n_accepted: int = 0
    n_rejected: int = 0
    n_accepted_without_motion: int = 0
    n_missing_but_track_supported: int = 0
    n_warmup: int = 0
    mean_foreground_ratio: float = 0.0
    mog2_ms: float = 0.0
    validate_ms: float = 0.0


DEFAULT_MOTION_CFG: dict[str, Any] = {
    "enabled": True,
    "history": 500,
    "var_threshold": 16.0,
    "detect_shadows": True,
    "morphology_kernel": 3,
    "warmup_frames": 30,
    "min_foreground_ratio": 0.05,
    "min_bottom_ratio": 0.02,
    "strong_detection_confidence": 0.50,
    "existing_track_grace_frames": 30,
    "existing_track_iou": 0.30,
    # Dwie niezależne kary (ten sam sygnał ruchu, różne miejsca w potoku)
    "soft_penalty_on_confidence": True,
    "soft_penalty_on_global_cost": True,
    "soft_penalty_confidence_max": 0.15,
    "soft_penalty_global_max": 0.15,
    "bottom_fraction": 0.35,
}


def clip_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = map(float, box[:4])
    x1_i = int(max(0, min(width - 1, np.floor(x1))))
    y1_i = int(max(0, min(height - 1, np.floor(y1))))
    x2_i = int(max(0, min(width, np.ceil(x2))))
    y2_i = int(max(0, min(height, np.ceil(y2))))
    if x2_i <= x1_i or y2_i <= y1_i:
        return None
    return x1_i, y1_i, x2_i, y2_i


def build_detection_mask(shape_hw: tuple[int, int], boxes: np.ndarray) -> np.ndarray:
    """Obraz A: binarna maska prostokątów detektora (0/255)."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if boxes is None or len(boxes) == 0:
        return mask
    for box in np.asarray(boxes, dtype=np.float32).reshape(-1, 4):
        clipped = clip_box(box, w, h)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
    return mask


def bbox_metrics(
    fg_mask: np.ndarray,
    det_mask: np.ndarray,
    box: Sequence[float],
    *,
    bottom_fraction: float = 0.35,
) -> tuple[float, float, float]:
    """
    Zwraca (foreground_ratio, bottom_ratio, symmetric_difference_ratio) w obrębie bboxa.
    Miary niezależne od rozmiaru całej klatki.
    """
    h, w = fg_mask.shape[:2]
    clipped = clip_box(box, w, h)
    if clipped is None:
        return 0.0, 0.0, 1.0
    x1, y1, x2, y2 = clipped
    area = float((x2 - x1) * (y2 - y1))
    if area <= 0:
        return 0.0, 0.0, 1.0

    fg_roi = fg_mask[y1:y2, x1:x2]
    det_roi = det_mask[y1:y2, x1:x2]
    fg_count = float(np.count_nonzero(fg_roi == 255))
    foreground_ratio = fg_count / area

    bh = max(1, int(round((y2 - y1) * bottom_fraction)))
    yb = y2 - bh
    bottom_roi = fg_mask[yb:y2, x1:x2]
    bottom_area = float(bottom_roi.size) if bottom_roi.size else 1.0
    bottom_ratio = float(np.count_nonzero(bottom_roi == 255)) / bottom_area

    xor_roi = cv2.bitwise_xor(fg_roi, det_roi)
    symmetric_difference_ratio = float(np.count_nonzero(xor_roi == 255)) / area
    return foreground_ratio, bottom_ratio, symmetric_difference_ratio


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, a[:4])
    bx1, by1, bx2, by2 = map(float, b[:4])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_existing_track(
    box: Sequence[float],
    tracks_from_previous_frame: Sequence[dict[str, Any]] | None,
    *,
    iou_thresh: float = 0.30,
) -> bool:
    if not tracks_from_previous_frame:
        return False
    for trk in tracks_from_previous_frame:
        tb = trk.get("box")
        if tb is None:
            continue
        if iou_xyxy(box, tb) >= iou_thresh:
            return True
    return False


class MotionMaskValidator:
    """
    Utrzymuje model MOG2 per kamera i waliduje detekcje względem maski ruchu.

    Decyzja (po warm-up):
      istniejący track + detekcja YOLO → akceptuj (nawet bez ruchu MOG2)
      foreground_ratio >= min → akceptuj
      conf >= strong_detection_confidence → akceptuj jako uncertain
      w przeciwnym razie → odrzuć

    Dwie niezależne kary (włączane osobno w YAML):
      soft_penalty_on_confidence — obniża conf przed SCT
      soft_penalty_on_global_cost — soft_penalty_global → koszt wyglądu w asocjacji globalnej (use_motion_penalty)
    """

    def __init__(self, cfg: dict[str, Any] | None = None):
        merged = {**DEFAULT_MOTION_CFG, **(cfg or {})}
        # Kompatybilność wsteczna: stary klucz use_soft_penalty włącza obie kary
        if cfg and "use_soft_penalty" in cfg and "soft_penalty_on_confidence" not in cfg:
            legacy = bool(cfg.get("use_soft_penalty"))
            merged["soft_penalty_on_confidence"] = legacy
            merged["soft_penalty_on_global_cost"] = legacy
        if cfg and "soft_penalty_max" in cfg:
            if "soft_penalty_confidence_max" not in cfg:
                merged["soft_penalty_confidence_max"] = float(cfg["soft_penalty_max"])
            if "soft_penalty_global_max" not in cfg:
                merged["soft_penalty_global_max"] = float(cfg["soft_penalty_max"])
        self.cfg = merged
        self.enabled = bool(self.cfg.get("enabled", True))
        k = int(self.cfg.get("morphology_kernel", 3))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, k), max(1, k)))
        self.back_sub = cv2.createBackgroundSubtractorMOG2(
            history=int(self.cfg.get("history", 500)),
            varThreshold=float(self.cfg.get("var_threshold", 16.0)),
            detectShadows=bool(self.cfg.get("detect_shadows", True)),
        )
        self.frame_count = 0
        self.last_fg_mask: np.ndarray | None = None
        self.last_det_mask: np.ndarray | None = None
        self.last_stats = FrameValidationStats()

    @property
    def in_warmup(self) -> bool:
        return self.frame_count <= int(self.cfg.get("warmup_frames", 30))

    def update_foreground(self, frame: np.ndarray) -> np.ndarray:
        """Aktualizuje MOG2 i zwraca binarną maskę B (0/255), bez cieni 127."""
        import time

        t0 = time.perf_counter()
        self.frame_count += 1
        raw = self.back_sub.apply(frame)
        # Usuń cienie (127) — zostaw tylko pewny pierwszy plan (255)
        _, mask_b = cv2.threshold(raw, 254, 255, cv2.THRESH_BINARY)
        mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_OPEN, self.kernel)
        self.last_fg_mask = mask_b
        self.last_stats.mog2_ms = (time.perf_counter() - t0) * 1000.0
        return mask_b

    def _motion_uncertainty(self, foreground_ratio: float, max_penalty: float) -> float:
        """Skalar niepewności ruchu ∈ [0, max_penalty]; 0 gdy fg_ratio ≥ próg."""
        mn = float(self.cfg.get("min_foreground_ratio", 0.05))
        mx = float(max_penalty)
        if mx <= 0 or foreground_ratio >= mn:
            return 0.0
        return float(mx * (1.0 - foreground_ratio / max(mn, 1e-6)))

    def validate_detections(
        self,
        frame: np.ndarray,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
        tracks_from_previous_frame: Sequence[dict[str, Any]] | None = None,
        previous_tracks: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], FrameValidationStats]:
        """
        Waliduje detekcje. Zwraca przefiltrowane (xyxy, conf, cls), metadane per zachowana
        detekcja oraz statystyki klatki.

        tracks_from_previous_frame / previous_tracks: tor SCT z klatki t-1 (aliasy).
        """
        import time

        if tracks_from_previous_frame is None:
            tracks_from_previous_frame = previous_tracks

        stats = FrameValidationStats()
        self.last_stats = stats
        xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4) if xyxy is not None else np.zeros((0, 4), np.float32)
        conf = np.asarray(conf, dtype=np.float32).reshape(-1) if conf is not None else np.zeros((0,), np.float32)
        cls = np.asarray(cls, dtype=np.float32).reshape(-1) if cls is not None else np.zeros((0,), np.float32)
        stats.n_before = int(len(xyxy))

        if not self.enabled:
            meta = [
                {
                    "foreground_ratio": 1.0,
                    "bottom_ratio": 1.0,
                    "symmetric_difference_ratio": 0.0,
                    "motion_status": "disabled",
                    "validated": True,
                    "soft_penalty_confidence": 0.0,
                    "soft_penalty_global": 0.0,
                }
                for _ in range(len(xyxy))
            ]
            stats.n_accepted = stats.n_before
            return xyxy, conf, cls, meta, stats

        t0 = time.perf_counter()
        fg = self.update_foreground(frame)
        det_mask = build_detection_mask(fg.shape[:2], xyxy)
        self.last_det_mask = det_mask

        keep_xyxy: list[np.ndarray] = []
        keep_conf: list[float] = []
        keep_cls: list[float] = []
        meta: list[dict[str, Any]] = []
        fg_ratios: list[float] = []

        min_fg = float(self.cfg.get("min_foreground_ratio", 0.05))
        strong = float(self.cfg.get("strong_detection_confidence", 0.50))
        iou_thr = float(self.cfg.get("existing_track_iou", 0.30))
        bottom_frac = float(self.cfg.get("bottom_fraction", 0.35))
        use_conf_pen = bool(self.cfg.get("soft_penalty_on_confidence", True))
        use_glob_pen = bool(self.cfg.get("soft_penalty_on_global_cost", True))
        conf_max = float(self.cfg.get("soft_penalty_confidence_max", 0.15))
        glob_max = float(self.cfg.get("soft_penalty_global_max", 0.15))

        for i in range(len(xyxy)):
            box = xyxy[i]
            c = float(conf[i]) if i < len(conf) else 0.0
            fg_r, bot_r, xor_r = bbox_metrics(fg, det_mask, box, bottom_fraction=bottom_frac)
            fg_ratios.append(fg_r)
            has_track = match_existing_track(box, tracks_from_previous_frame, iou_thresh=iou_thr)

            if self.in_warmup:
                status = "warmup"
                validated = True
                stats.n_warmup += 1
            elif has_track:
                if fg_r >= min_fg:
                    status = "consistent"
                else:
                    status = "missing_but_track_supported"
                    stats.n_missing_but_track_supported += 1
                    stats.n_accepted_without_motion += 1
                validated = True
            elif fg_r >= min_fg:
                status = "consistent"
                validated = True
            elif c >= strong:
                status = "uncertain_strong_det"
                validated = True
                stats.n_accepted_without_motion += 1
            else:
                status = "rejected_no_motion"
                validated = False

            # Kara 1: confidence przed SCT (tylko niepewne / track bez ruchu)
            pen_conf = 0.0
            if (
                validated
                and use_conf_pen
                and status in {"uncertain_strong_det", "missing_but_track_supported"}
            ):
                pen_conf = self._motion_uncertainty(fg_r, conf_max)

            # Kara 2: koszt globalny (osobny limit; te same statusy albo każdy zaakceptowany z niskim ruchem)
            pen_glob = 0.0
            if validated and use_glob_pen and status in {"uncertain_strong_det", "missing_but_track_supported"}:
                pen_glob = self._motion_uncertainty(fg_r, glob_max)

            adj_conf = c
            if pen_conf > 0:
                adj_conf = float(max(0.01, c * (1.0 - pen_conf)))

            if validated:
                keep_xyxy.append(box)
                keep_conf.append(adj_conf)
                keep_cls.append(float(cls[i]) if i < len(cls) else 0.0)
                meta.append(
                    {
                        "foreground_ratio": fg_r,
                        "bottom_ratio": bot_r,
                        "symmetric_difference_ratio": xor_r,
                        "motion_status": status,
                        "validated": True,
                        "soft_penalty_confidence": pen_conf,
                        "soft_penalty_global": pen_glob,
                    }
                )
                stats.n_accepted += 1
            else:
                stats.n_rejected += 1

        stats.mean_foreground_ratio = float(np.mean(fg_ratios)) if fg_ratios else 0.0
        stats.validate_ms = (time.perf_counter() - t0) * 1000.0
        self.last_stats = stats

        if not keep_xyxy:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                meta,
                stats,
            )
        return (
            np.asarray(keep_xyxy, dtype=np.float32),
            np.asarray(keep_conf, dtype=np.float32),
            np.asarray(keep_cls, dtype=np.float32),
            meta,
            stats,
        )


def format_stats_log(camera_id: Any, frame_idx: int, stats: FrameValidationStats, n_tracks: int) -> str:
    return (
        f"[Kamera {camera_id}][f={frame_idx}] motion_validation: "
        f"before={stats.n_before} accepted={stats.n_accepted} rejected={stats.n_rejected} "
        f"no_motion_ok={stats.n_accepted_without_motion} "
        f"missing_but_track_supported={stats.n_missing_but_track_supported} "
        f"warmup={stats.n_warmup} mean_fg={stats.mean_foreground_ratio:.3f} "
        f"tracks={n_tracks} mog2_ms={stats.mog2_ms:.1f} validate_ms={stats.validate_ms:.1f}"
    )


# ---------------------------------------------------------------------------
# Opcjonalny podgląd diagnostyczny (nie używany przez main.py)
# ---------------------------------------------------------------------------
def _demo_main() -> None:
    """Diagnostyczny podgląd masek — nie jest częścią potoku MCMT."""
    from src.device import get_torch_device
    from ultralytics import YOLO

    video_path = "data/grzybowska.mp4"
    device = get_torch_device()
    model = YOLO("models/yolov8m.pt")
    model.to(device)
    validator = MotionMaskValidator()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Błąd wczytywania wideo.")
        return
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, device=device, verbose=False, classes=[0], conf=0.2)
        boxes = results[0].boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
        else:
            xyxy = np.zeros((0, 4), np.float32)
            conf = np.zeros((0,), np.float32)
            cls = np.zeros((0,), np.float32)
        xyxy, conf, cls, _, _ = validator.validate_detections(frame, xyxy, conf, cls)
        fg = validator.last_fg_mask
        det = validator.last_det_mask
        if fg is not None and det is not None:
            xor = cv2.bitwise_xor(fg, det)
            scale = 0.5
            cv2.imshow("frame", cv2.resize(frame, (0, 0), fx=scale, fy=scale))
            cv2.imshow("MOG2 foreground mask", cv2.resize(fg, (0, 0), fx=scale, fy=scale))
            cv2.imshow("YOLO detection mask", cv2.resize(det, (0, 0), fx=scale, fy=scale))
            cv2.imshow("Symmetric difference", cv2.resize(xor, (0, 0), fx=scale, fy=scale))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _demo_main()
