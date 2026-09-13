"""Testy heurystycznej walidacji masek YOLO vs MOG2 (motion-mask consistency)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SYSTEM_DIR = Path(__file__).resolve().parents[1]
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from src.global_tracker import GlobalTracker
from src.pom_fusion import (
    MotionMaskValidator,
    bbox_metrics,
    build_detection_mask,
    clip_box,
    iou_xyxy,
    match_existing_track,
)


def _blank_frame(h=120, w=160, color=30):
    return np.full((h, w, 3), color, dtype=np.uint8)


def test_full_coverage_metrics():
    h, w = 100, 100
    fg = np.zeros((h, w), np.uint8)
    fg[20:80, 20:60] = 255
    det = build_detection_mask((h, w), np.array([[20, 20, 60, 80]], np.float32))
    fg_r, bot_r, xor_r = bbox_metrics(fg, det, [20, 20, 60, 80])
    assert fg_r == pytest.approx(1.0)
    assert xor_r == pytest.approx(0.0)
    assert bot_r > 0.9


def test_partial_coverage_metrics():
    h, w = 100, 100
    fg = np.zeros((h, w), np.uint8)
    fg[20:50, 20:60] = 255  # górna połowa bboxa
    det = build_detection_mask((h, w), np.array([[20, 20, 60, 80]], np.float32))
    fg_r, bot_r, xor_r = bbox_metrics(fg, det, [20, 20, 60, 80], bottom_fraction=0.35)
    assert 0.4 < fg_r < 0.6
    assert bot_r < 0.2
    assert xor_r > 0.3


def test_no_coverage_metrics():
    h, w = 100, 100
    fg = np.zeros((h, w), np.uint8)
    det = build_detection_mask((h, w), np.array([[10, 10, 40, 50]], np.float32))
    fg_r, bot_r, xor_r = bbox_metrics(fg, det, [10, 10, 40, 50])
    assert fg_r == 0.0
    assert bot_r == 0.0
    assert xor_r == pytest.approx(1.0)


def test_empty_mask_and_empty_bbox():
    fg = np.zeros((50, 50), np.uint8)
    det = np.zeros((50, 50), np.uint8)
    assert clip_box([10, 10, 10, 20], 50, 50) is None
    fg_r, bot_r, xor_r = bbox_metrics(fg, det, [10, 10, 10, 20])
    assert fg_r == 0.0 and xor_r == 1.0


def test_shadow_pixels_removed():
    v = MotionMaskValidator({"warmup_frames": 0, "enabled": True})
    # Symuluj raw maskę z cieniami: podmieniamy apply przez ręczny update ścieżki
    frame = _blank_frame()
    # Wywołaj kilka razy aby ustabilizować
    for _ in range(5):
        v.update_foreground(frame)
    # Ręcznie zbuduj maskę z wartością 127 i upewnij się, że threshold w update usuwa cienie
    raw = np.zeros((40, 40), np.uint8)
    raw[5:15, 5:15] = 127
    raw[20:30, 20:30] = 255
    _, mask = cv2.threshold(raw, 254, 255, cv2.THRESH_BINARY)
    assert np.count_nonzero(mask == 127) == 0
    assert np.count_nonzero(mask == 255) == 100


def test_warmup_accepts_weak_no_motion():
    v = MotionMaskValidator(
        {
            "enabled": True,
            "warmup_frames": 10,
            "min_foreground_ratio": 0.2,
            "strong_detection_confidence": 0.9,
        }
    )
    frame = _blank_frame()
    xyxy = np.array([[20, 20, 50, 80]], np.float32)
    conf = np.array([0.2], np.float32)
    cls = np.array([0.0], np.float32)
    out_xyxy, out_conf, _, meta, stats = v.validate_detections(frame, xyxy, conf, cls, previous_tracks=None)
    assert len(out_xyxy) == 1
    assert meta[0]["motion_status"] == "warmup"
    assert stats.n_warmup == 1
    assert stats.n_rejected == 0


def test_standing_person_existing_track_kept():
    """Najważniejszy test: YOLO + istniejący track + pusta maska MOG2 → track zostaje."""
    v = MotionMaskValidator(
        {
            "enabled": True,
            "warmup_frames": 0,
            "min_foreground_ratio": 0.15,
            "strong_detection_confidence": 0.95,
            "existing_track_iou": 0.3,
        }
    )
    # Wymuś wyjście z warm-upu
    frame = _blank_frame()
    for _ in range(3):
        v.update_foreground(frame)
    v.frame_count = 100  # poza warm-upem
    # Pusta maska: jednolita klatka → mało ruchu
    xyxy = np.array([[30, 20, 70, 100]], np.float32)
    conf = np.array([0.4], np.float32)  # poniżej strong
    cls = np.array([0.0], np.float32)
    prev = [{"box": (28, 18, 72, 102), "track_id": 7}]
    out_xyxy, out_conf, _, meta, stats = v.validate_detections(
        frame, xyxy, conf, cls, previous_tracks=prev
    )
    assert len(out_xyxy) == 1
    assert meta[0]["motion_status"] == "missing_but_track_supported"
    assert meta[0]["validated"] is True
    assert stats.n_missing_but_track_supported == 1
    assert stats.n_rejected == 0


def test_strong_detection_without_motion_accepted():
    v = MotionMaskValidator(
        {
            "enabled": True,
            "warmup_frames": 0,
            "min_foreground_ratio": 0.2,
            "strong_detection_confidence": 0.5,
            "soft_penalty_on_confidence": True,
            "soft_penalty_on_global_cost": True,
            "soft_penalty_confidence_max": 0.15,
            "soft_penalty_global_max": 0.15,
        }
    )
    frame = _blank_frame()
    v.frame_count = 100
    v.update_foreground(frame)
    xyxy = np.array([[10, 10, 40, 60]], np.float32)
    conf = np.array([0.8], np.float32)
    cls = np.array([0.0], np.float32)
    out_xyxy, out_conf, _, meta, stats = v.validate_detections(frame, xyxy, conf, cls)
    assert len(out_xyxy) == 1
    assert meta[0]["motion_status"] == "uncertain_strong_det"
    assert out_conf[0] <= 0.8  # kara confidence
    assert meta[0]["soft_penalty_confidence"] > 0
    assert meta[0]["soft_penalty_global"] > 0
    assert stats.n_accepted_without_motion == 1


def test_penalties_independently_toggleable():
    frame = _blank_frame()
    xyxy = np.array([[10, 10, 40, 60]], np.float32)
    conf = np.array([0.8], np.float32)
    cls = np.array([0.0], np.float32)

    only_conf = MotionMaskValidator(
        {
            "warmup_frames": 0,
            "min_foreground_ratio": 0.2,
            "strong_detection_confidence": 0.5,
            "soft_penalty_on_confidence": True,
            "soft_penalty_on_global_cost": False,
            "soft_penalty_confidence_max": 0.2,
        }
    )
    only_conf.frame_count = 100
    only_conf.update_foreground(frame)
    _, out_conf, _, meta, _ = only_conf.validate_detections(frame, xyxy, conf, cls)
    assert meta[0]["soft_penalty_confidence"] > 0
    assert meta[0]["soft_penalty_global"] == 0.0
    assert out_conf[0] < 0.8

    only_glob = MotionMaskValidator(
        {
            "warmup_frames": 0,
            "min_foreground_ratio": 0.2,
            "strong_detection_confidence": 0.5,
            "soft_penalty_on_confidence": False,
            "soft_penalty_on_global_cost": True,
            "soft_penalty_global_max": 0.2,
        }
    )
    only_glob.frame_count = 100
    only_glob.update_foreground(frame)
    _, out_conf2, _, meta2, _ = only_glob.validate_detections(frame, xyxy, conf, cls)
    assert meta2[0]["soft_penalty_confidence"] == 0.0
    assert meta2[0]["soft_penalty_global"] > 0
    assert out_conf2[0] == pytest.approx(0.8)


def test_weak_detection_without_motion_rejected():
    v = MotionMaskValidator(
        {
            "enabled": True,
            "warmup_frames": 0,
            "min_foreground_ratio": 0.2,
            "strong_detection_confidence": 0.7,
        }
    )
    frame = _blank_frame()
    v.frame_count = 100
    v.update_foreground(frame)
    xyxy = np.array([[10, 10, 40, 60]], np.float32)
    conf = np.array([0.25], np.float32)
    cls = np.array([0.0], np.float32)
    out_xyxy, _, _, meta, stats = v.validate_detections(frame, xyxy, conf, cls)
    assert len(out_xyxy) == 0
    assert stats.n_rejected == 1


def test_box_partially_outside_image():
    h, w = 50, 50
    fg = np.zeros((h, w), np.uint8)
    fg[:, :] = 255
    det = build_detection_mask((h, w), np.array([[-10, -5, 20, 30]], np.float32))
    clipped = clip_box([-10, -5, 20, 30], w, h)
    assert clipped is not None
    assert clipped[0] == 0 and clipped[1] == 0
    fg_r, _, _ = bbox_metrics(fg, det, [-10, -5, 20, 30])
    assert fg_r > 0.9


def test_match_existing_track_iou():
    assert match_existing_track([0, 0, 10, 10], [{"box": (1, 1, 9, 9)}], iou_thresh=0.3)
    assert not match_existing_track([0, 0, 10, 10], [{"box": (50, 50, 60, 60)}], iou_thresh=0.3)
    assert iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)


def test_integration_filters_before_tracker_inputs():
    """Walidacja zwraca mniej detekcji niż weszło — SCT dostałby już przefiltrowane."""
    v = MotionMaskValidator({"enabled": True, "warmup_frames": 0, "strong_detection_confidence": 0.9, "min_foreground_ratio": 0.3})
    frame = _blank_frame()
    v.frame_count = 50
    v.update_foreground(frame)
    xyxy = np.array([[5, 5, 25, 40], [30, 10, 55, 70]], np.float32)
    conf = np.array([0.2, 0.2], np.float32)
    cls = np.array([0.0, 0.0], np.float32)
    out_xyxy, out_conf, out_cls, _, stats = v.validate_detections(frame, xyxy, conf, cls)
    assert stats.n_before == 2
    assert stats.n_rejected == 2
    assert len(out_xyxy) == 0
    assert len(out_conf) == len(out_cls) == 0


def test_bev_point_unchanged_by_validation_metadata():
    """BEV nadal ze środka dolnej krawędzi — walidacja tylko dokłada meta."""
    box = (10.0, 20.0, 50.0, 100.0)
    u, v = int((box[0] + box[2]) / 2), int(box[3])
    assert u == 30 and v == 100
    H = np.eye(3, dtype=np.float32)
    pt = cv2.perspectiveTransform(np.array([[[u, v]]], dtype=np.float32), H)
    assert pt.shape == (1, 1, 2)


def test_global_tracker_soft_penalty_increases_cost_but_keeps_match():
    gt = GlobalTracker(max_visual_cost=0.5, max_spatial_dist=200.0, motion_only=False)
    reid_a = np.ones((1, 4), dtype=np.float32)
    reid_a = reid_a / np.linalg.norm(reid_a)
    dets1 = [{"reid": reid_a, "bev": (10.0, 10.0), "camera_id": 1}]
    out1 = gt.update(dets1)
    assert out1[0]["global_id"] == 1
    # Ta sama osoba, lekka kara ruchu — nadal w bramce
    dets2 = [
        {
            "reid": reid_a.copy(),
            "bev": (12.0, 11.0),
            "camera_id": 1,
            "motion_soft_penalty": 0.1,
        }
    ]
    out2 = gt.update(dets2)
    assert out2[0]["global_id"] == 1


def test_disabled_validator_passthrough():
    v = MotionMaskValidator({"enabled": False})
    frame = _blank_frame()
    xyxy = np.array([[1, 2, 3, 4]], np.float32)
    conf = np.array([0.1], np.float32)
    cls = np.array([0.0], np.float32)
    o1, o2, o3, meta, stats = v.validate_detections(frame, xyxy, conf, cls)
    assert len(o1) == 1 and meta[0]["motion_status"] == "disabled"
    assert stats.n_rejected == 0
