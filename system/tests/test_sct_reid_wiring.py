"""Ekstraktor Re-ID musi faktycznie trafiać do trackerów SCT (Ultralytics i lokalnych)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.protocol import SYSTEM_DIR
from trackers.adapter import SCTTrackerAdapter

BASE = load_config(SYSTEM_DIR / "configs" / "experiment.yaml")


class CountingExtractor:
    name = "counting"
    embedding_dim = 8
    min_crop_size = 2

    def __init__(self):
        self.calls = 0

    def extract(self, crops):
        self.calls += 1
        return np.ones((len(crops), self.embedding_dim), dtype=np.float32)

    def extract_from_frame(self, frame, box):
        return np.ones(self.embedding_dim, dtype=np.float32)


def _frames(n=4):
    rng = np.random.default_rng(0)
    for i in range(n):
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        xyxy = np.array([[20 + i, 30, 80 + i, 200], [150 + i, 40, 210 + i, 210]], dtype=np.float32)
        yield frame, xyxy, np.array([0.9, 0.85], dtype=np.float32), np.zeros(2, dtype=np.float32)


@pytest.mark.parametrize("tracker", ["BoT-SORT", "Deep_OC-SORT", "TrackTrack", "Hybrid-SORT"])
def test_extractor_is_called_by_sct_tracker(tracker):
    extractor = CountingExtractor()
    adapter = SCTTrackerAdapter(BASE, tracker_name=tracker, reid_extractor=extractor)
    for frame, xyxy, conf, cls in _frames():
        adapter.update(xyxy, conf, cls, frame)
    assert extractor.calls > 0, f"{tracker} nie wywołał ekstraktora Re-ID"


@pytest.mark.parametrize("tracker", ["ByteTrack", "BoostTrack++"])
def test_trackers_without_appearance_ignore_extractor(tracker):
    extractor = CountingExtractor()
    adapter = SCTTrackerAdapter(BASE, tracker_name=tracker, reid_extractor=extractor)
    for frame, xyxy, conf, cls in _frames():
        adapter.update(xyxy, conf, cls, frame)
    assert extractor.calls == 0
