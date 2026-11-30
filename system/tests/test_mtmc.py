"""Asocjacja globalna MTMC, geometria WILDTRACK i miary przejść między kamerami."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from main import _synchronized_frames
from run_mtmc_ablation import grid_points, select
from src.mtmc_association import MultiCameraAssociator, associate_stream
from src.mtmc_eval import handover_metrics, match_ids
from src.wildtrack_geometry import image_to_ground_homography, position_to_world, project

A = np.array([1.0, 0.0, 0.0, 0.0])
B = np.array([0.0, 1.0, 0.0, 0.0])


def obs(cam, local, bev=(0.0, 0.0), reid=A, box=(0, 0, 10, 20)):
    return {"camera_id": cam, "local_track_id": local, "bev": bev, "reid": reid, "box": box}


def two_cameras(mode, *, bev2=(0.0, 0.0), reid2=A, **params):
    a = MultiCameraAssociator(mode, min_tracklet_frames=1, **params)
    a.update(1, [obs(1, 7)])
    a.update(2, [obs(1, 7), obs(2, 3, bev=bev2, reid=reid2)])
    return a.global_id(1, 7), a.global_id(2, 3)


@pytest.mark.parametrize("mode", ["reid", "bev", "reid_bev"])
def test_same_person_in_two_cameras_gets_one_global_id(mode):
    g1, g2 = two_cameras(mode)
    assert g1 == g2 == 1


def test_without_association_each_camera_has_own_ids():
    g1, g2 = two_cameras("none")
    assert g1 != g2


def test_reid_only_ignores_ground_position():
    g1, g2 = two_cameras("reid", bev2=(5000.0, 0.0))
    assert g1 == g2


def test_bev_only_ignores_appearance():
    g1, g2 = two_cameras("bev", reid2=B)
    assert g1 == g2


def test_reid_bev_requires_both_cues():
    assert len(set(two_cameras("reid_bev", bev2=(5000.0, 0.0)))) == 2
    assert len(set(two_cameras("reid_bev", reid2=B))) == 2


def test_spatial_gate_grows_with_time_gap():
    a = MultiCameraAssociator("bev", min_tracklet_frames=1, max_spatial_dist=50.0, max_speed=100.0, fps=2.0)
    a.update(1, [obs(1, 1, bev=(0.0, 0.0))])
    a.update(5, [obs(2, 1, bev=(180.0, 0.0))])  # 2 s przerwy: bramka 50 + 100·2 = 250 cm
    assert a.global_id(2, 1) == a.global_id(1, 1)


def test_identity_cannot_hold_two_tracklets_in_one_camera_at_once():
    a = MultiCameraAssociator("reid", min_tracklet_frames=1)
    a.update(1, [obs(1, 1)])
    a.update(2, [obs(1, 1), obs(1, 2)])
    assert a.global_id(1, 1) != a.global_id(1, 2)


def test_fragmented_sct_track_is_relinked_in_same_camera():
    a = MultiCameraAssociator("reid", min_tracklet_frames=1)
    a.update(1, [obs(1, 1)])
    a.update(2, [obs(1, 2)])
    assert a.global_id(1, 1) == a.global_id(1, 2)


def test_decision_is_delayed_and_applied_to_all_rows_of_tracklet():
    frames = [
        {"frame_idx": 1, "observations": [obs(1, 1)]},
        {"frame_idx": 2, "observations": [obs(1, 1), obs(2, 9)]},
        {"frame_idx": 3, "observations": [obs(1, 1), obs(2, 9)]},
        {"frame_idx": 4, "observations": [obs(1, 1), obs(2, 9)]},
    ]
    rows = associate_stream(frames, "reid", {"min_tracklet_frames": 3})
    assert {gid for _, _, gid, _ in rows} == {1}


def test_roi_drops_observations_outside_annotated_area():
    frames = [{"frame_idx": 1, "observations": [obs(1, 1, bev=(0.0, 0.0)), obs(1, 2, bev=(5000.0, 0.0))]}]
    rows = associate_stream(frames, "none", {"min_tracklet_frames": 1},
                            roi={"x_min": -10, "x_max": 10, "y_min": -10, "y_max": 10})
    assert len(rows) == 1


def test_resumed_sct_track_overlapping_same_identity_is_split():
    a = MultiCameraAssociator("reid", min_tracklet_frames=1)
    a.update(1, [obs(1, 1)])
    a.update(2, [obs(1, 2)])  # nowy tracklet tej samej osoby → to samo Global ID
    a.update(3, [obs(1, 1), obs(1, 2)])  # stary tor wrócił równolegle
    assert a.global_id(1, 1) != a.global_id(1, 2)


def _handover_stream():
    return [
        {"frame_idx": 1, "observations": [obs(1, 1, bev=(0.0, 0.0))]},
        {"frame_idx": 2, "observations": [obs(1, 1, bev=(10.0, 0.0)), obs(2, 4, bev=(20.0, 0.0))]},
        {"frame_idx": 8, "observations": [obs(3, 2, bev=(300.0, 0.0))]},
        {"frame_idx": 9, "observations": [obs(1, 5, reid=B, bev=(9000.0, 0.0))]},
    ]


@pytest.mark.parametrize("mode", ["none", "reid", "bev", "reid_bev"])
def test_recording_events_does_not_change_association(mode):
    params = {"min_tracklet_frames": 1, "max_speed": 100.0, "fps": 2.0}
    events: list = []
    assert associate_stream(_handover_stream(), mode, params) == \
        associate_stream(_handover_stream(), mode, params, events=events)
    assert len(events) == 4


def test_events_describe_simultaneous_and_after_gap_matches():
    events: list = []
    associate_stream(_handover_stream(), "bev", {"min_tracklet_frames": 1, "max_spatial_dist": 50.0,
                                                 "max_speed": 100.0, "fps": 2.0}, events=events)
    by_cam = {(e["camera_id"], e["local_track_id"]): e for e in events}
    assert not by_cam[(1, 1)]["matched"]
    simultaneous = by_cam[(2, 4)]
    assert simultaneous["matched"] and simultaneous["simultaneous"] and simultaneous["gap_s"] == 0.0
    after_gap = by_cam[(3, 2)]  # 3 s przerwy: bramka 50 + 100·3 = 350 cm; ostatnia pozycja tożsamości (20, 0)
    assert after_gap["matched"] and not after_gap["simultaneous"]
    assert after_gap["gap_s"] == pytest.approx(3.0)
    assert after_gap["gate_cm"] == pytest.approx(350.0) and after_gap["dist_cm"] == pytest.approx(280.0)
    assert not by_cam[(1, 5)]["matched"]


def test_gate_summary_counts_and_bins():
    from run_mtmc_diagnostics import gate_summary

    events = [
        {"matched": False},
        {"matched": True, "simultaneous": True, "gap_s": 0.0, "dist_cm": 20.0, "gate_cm": 50.0},
        {"matched": True, "simultaneous": False, "gap_s": 3.0, "dist_cm": 290.0, "gate_cm": 350.0},
        {"matched": True, "simultaneous": False, "gap_s": 0.5, "dist_cm": 40.0, "gate_cm": 100.0},
    ]
    s = gate_summary(events, {"x_min": 0.0, "x_max": 300.0, "y_min": 0.0, "y_max": 400.0})
    assert (s["decisions"], s["new_ids"], s["matched"]) == (4, 1, 3)
    assert (s["matched_simultaneous"], s["matched_after_gap"]) == (1, 2)
    assert s["gap_bins_after_gap"]["(0, 1] s"] == 1 and s["gap_bins_after_gap"]["(2.5, 5] s"] == 1
    assert s["gate_over_roi_diagonal_pct_median"] == pytest.approx(45.0)


def test_homography_maps_ground_points_back():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    rvec = np.array([1.8, 0.3, -0.2])
    tvec = np.array([-300.0, 50.0, 1500.0])
    H = image_to_ground_homography(K, rvec, tvec)
    world = np.array([[[120.0, -340.0, 0.0]]])
    img, _ = cv2.projectPoints(world, rvec, tvec, K, None)
    x, y = project(H, *img[0, 0])
    assert x == pytest.approx(120.0, abs=1e-6) and y == pytest.approx(-340.0, abs=1e-6)


def test_position_id_grid():
    assert position_to_world(0) == (-300.0, -900.0)
    assert position_to_world(481) == (-297.5, -897.5)


def test_handover_metrics_count_entry_into_second_camera():
    box = (0.0, 0.0, 10.0, 20.0)
    gt = {"C1": {1: [(5, box)], 2: [(5, box)]}, "C2": {2: [(5, box)]}}
    good = {"C1": {1: [(1, box)], 2: [(1, box)]}, "C2": {2: [(1, box)]}}
    bad = {"C1": {1: [(1, box)], 2: [(1, box)]}, "C2": {2: [(2, box)]}}
    m_good = handover_metrics(match_ids(gt, good), (1, 2))
    m_bad = handover_metrics(match_ids(gt, bad), (1, 2))
    assert m_good["handover_events"] == m_bad["handover_events"] == 1
    assert m_good["handover_acc"] == 100.0 and m_bad["handover_acc"] == 0.0
    assert m_good["cross_cam_consistency"] == 100.0 and m_bad["cross_cam_consistency"] == 0.0
    assert m_good["ids_per_person"] == 1.0 and m_bad["ids_per_person"] == 2.0


def test_frames_are_released_only_when_every_camera_delivered():
    packets = [
        {"camera_id": 1, "frame_idx": 1, "detections": ["a1"]},
        {"camera_id": 1, "frame_idx": 2, "detections": ["a2"]},
        {"camera_id": 2, "frame_idx": 1, "detections": ["b1"]},
        {"camera_id": 2, "frame_idx": 2, "detections": ["b2"]},
    ]
    assert list(_synchronized_frames(iter(packets), [1, 2])) == [(1, ["a1", "b1"]), (2, ["a2", "b2"])]


def test_selection_uses_tie_break_then_grid_order():
    protocol = {"selection": {"metric": "MTMC_IDF1", "tie_break": ["MTMC_HOTA"]}}
    rows = [
        {"mode": "reid", "params": "a", "MTMC_IDF1": 50.0, "MTMC_HOTA": 40.0},
        {"mode": "reid", "params": "b", "MTMC_IDF1": 50.0, "MTMC_HOTA": 41.0},
        {"mode": "reid", "params": "c", "MTMC_IDF1": 50.0, "MTMC_HOTA": 41.0},
    ]
    assert select(rows, protocol)["reid"]["params"] == "b"


def test_grid_points_product():
    protocol = {"grid": {"none": {}, "reid_bev": {"max_visual_cost": [0.2, 0.3], "max_spatial_dist": [50.0]}}}
    assert grid_points(protocol, "none") == [{}]
    assert len(grid_points(protocol, "reid_bev")) == 2
