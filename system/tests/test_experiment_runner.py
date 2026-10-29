"""Budowa konfiguracji przebiegu, parsowanie TrackEval i wznawianie strojenia."""

from __future__ import annotations

import json

import pytest

from src.config import load_config, save_config
from src.experiment_runner import (
    COMBINED,
    Candidate,
    append_rows,
    assert_no_foreign_runs,
    build_run_config,
    completed_rows,
    foreign_runs,
    output_ids_of,
    parse_trackeval_detailed,
    read_rows,
    read_timing,
    run_folder_name,
    set_reid,
)
from src.protocol import SYSTEM_DIR, ProtocolError, config_fingerprint

BASE = load_config(SYSTEM_DIR / "configs" / "experiment.yaml")


def test_trackers_without_appearance_are_recorded_as_motion_only():
    assert Candidate.effective("yolov8m.pt", "ByteTrack", 0.05, "osnet").reid == "none"
    assert Candidate.effective("yolov8m.pt", "BoostTrack++", 0.05, "osnet").reid == "none"
    assert Candidate.effective("yolov8m.pt", "Hybrid-SORT", 0.05, "OSNet").reid == "osnet"


def test_mot17_results_use_sct_ids():
    assert output_ids_of(BASE) == "sct"
    assert BASE["datasets"]["wildtrack"]["output_ids"] == "global"


def test_runs_from_other_id_mode_are_detected(make_protocol, tmp_path):
    protocol = make_protocol()
    results = tmp_path / "results"
    csv_path = tmp_path / "per_sequence.csv"
    for folder, mode in (("tune__new", "sct"), ("tune__old", "global")):
        cfg = build_run_config(BASE, protocol, Candidate("yolov8m.pt", "Hybrid-SORT", 0.05, "osnet"))
        cfg["datasets"]["mot17"]["output_ids"] = mode
        save_config(cfg, results / folder / "run_config.yaml")
        append_rows(csv_path, [{"run_folder": folder, "seq": COMBINED, "status": "ok"}])
    append_rows(csv_path, [{"run_folder": "tune__missing", "seq": COMBINED, "status": "ok"}])

    assert foreign_runs(read_rows(csv_path), "sct", results) == ["tune__missing", "tune__old"]
    with pytest.raises(ProtocolError, match="Zarchiwizuj"):
        assert_no_foreign_runs(csv_path, "sct", results)
    assert_no_foreign_runs(tmp_path / "brak.csv", "sct", results)


def test_build_run_config_sets_candidate(make_protocol):
    protocol = make_protocol()
    cfg = build_run_config(BASE, protocol, Candidate("yolov10m.pt", "Deep_OC-SORT", 0.25, "none"))
    assert cfg["detection"]["model"] == "yolov10m.pt"
    assert cfg["detection"]["conf"] == 0.25
    assert cfg["sct_tracker"]["name"] == "Deep_OC-SORT"
    assert cfg["reid"]["extractor"] == "none"
    assert cfg["datasets"]["mot17"]["split"] == "train"
    assert BASE["detection"]["conf"] == 0.05, "bazowy config nie może być modyfikowany"


def test_ablation_twin_differs_only_in_reid(make_protocol):
    protocol = make_protocol()
    with_reid = build_run_config(BASE, protocol, Candidate("yolov8m.pt", "Hybrid-SORT", 0.05, "osnet"))
    twin = json.loads(json.dumps(with_reid))
    set_reid(twin, "none")
    assert config_fingerprint(twin) != config_fingerprint(with_reid)
    assert config_fingerprint(twin, include_reid=False) == config_fingerprint(with_reid, include_reid=False)


def test_fingerprint_survives_yaml_roundtrip(make_protocol, tmp_path):
    protocol = make_protocol()
    cfg = build_run_config(BASE, protocol, Candidate("yolov8m.pt", "Hybrid-SORT", 0.1, "osnet"))
    path = tmp_path / "run_config.yaml"
    save_config(cfg, path)
    assert config_fingerprint(load_config(path)) == config_fingerprint(cfg)


def test_run_folder_name_contains_conf_and_reid():
    name = run_folder_name("tune", Candidate("rt-detr-l.pt", "BoostTrack++", 0.1, "osnet"), "abcdef0123456789")
    assert name == "tune__rt-detr-l__BoostTrack++__conf0.10__reid-osnet__abcdef01"


def test_parse_trackeval_detailed_converts_units(tmp_path):
    path = tmp_path / "pedestrian_detailed.csv"
    path.write_text(
        "seq,HOTA___AUC,DetA___AUC,AssA___AUC,MOTA,IDF1,IDSW,MT\n"
        "MOT17-02-FRCNN,0.3,0.2,0.45,0.25,0.351,12.0,7.0\n"
        "COMBINED,0.31,0.21,0.46,0.26,0.36,20.0,9.0\n",
        encoding="utf-8",
    )
    parsed = parse_trackeval_detailed(path)
    assert parsed["MOT17-02-FRCNN"]["HOTA"] == 30.0
    assert parsed["MOT17-02-FRCNN"]["IDF1"] == 35.1
    assert parsed["MOT17-02-FRCNN"]["IDSW"] == 12
    assert parsed[COMBINED]["MT"] == 9


def test_read_timing_excludes_model_loading(tmp_path):
    (tmp_path / "timing").mkdir()
    (tmp_path / "timing" / "MOT17-02-FRCNN_cam1.json").write_text(
        json.dumps({"frames": 100, "det_s": 2.0, "motion_s": 0.5, "sct_s": 1.0, "reid_s": 1.5}), encoding="utf-8"
    )
    t = read_timing(tmp_path, "MOT17-02-FRCNN")
    assert t["det_ms_per_frame"] == 20.0
    assert t["proc_fps"] == 20.0


def test_completed_rows_requires_all_sequences_and_combined(tmp_path):
    csv_path = tmp_path / "rows.csv"
    base = {"config_sha": "x", "split": "tuning", "status": "ok"}
    append_rows(csv_path, [{**base, "seq": "MOT17-02"}, {**base, "seq": COMBINED}])
    rows = read_rows(csv_path)
    assert completed_rows(rows, "x", "tuning", ["MOT17-02"]) is not None
    assert completed_rows(rows, "x", "tuning", ["MOT17-02", "MOT17-04"]) is None
    assert completed_rows(rows, "x", "final_eval", ["MOT17-02"]) is None
