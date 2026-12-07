"""Testy pomocnicze dodatkowych eksperymentów MTMC (v_max, MOG2)."""

from __future__ import annotations

from run_mtmc_followup import VMAX_GRID_CMS, timing_summary


def test_vmax_grid_includes_original_and_zero():
    assert 0.0 in VMAX_GRID_CMS
    assert 200.0 in VMAX_GRID_CMS
    assert 140.0 in VMAX_GRID_CMS


def test_timing_summary_frame_weighted():
    manifest = {
        "timing_per_camera": {
            "C1": {"frames": 100, "det_s": 1.0, "motion_s": 2.0, "sct_s": 3.0, "reid_s": 4.0},
            "C2": {"frames": 300, "det_s": 6.0, "motion_s": 9.0, "sct_s": 12.0, "reid_s": 15.0},
        }
    }
    # det: (1000+6000)/400 = 17.5 ms
    out = timing_summary(manifest)
    assert out["det_ms"] == 17.5
    assert out["mog2_ms"] == 27.5
    assert out["sct_ms"] == 37.5
    assert out["reid_ms"] == 47.5
    assert out["total_ms"] == 130.0
    assert out["fps"] == 7.7
