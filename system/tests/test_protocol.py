"""Podział sekwencji, kontrola kompletności danych i odciski konfiguracji."""

from __future__ import annotations

import pytest

from src.protocol import (
    ProtocolError,
    assert_data_ready,
    check_sequence_data,
    config_fingerprint,
    load_protocol,
    parse_porcelain,
)


def _write_sequence(protocol, seq, *, n_images, seq_length):
    seq_dir = protocol.data_root / protocol.split_dir / protocol.folder_name(seq)
    (seq_dir / "img1").mkdir(parents=True)
    (seq_dir / "gt").mkdir()
    (seq_dir / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n", encoding="utf-8")
    (seq_dir / "seqinfo.ini").write_text(f"[Sequence]\nname={seq}\nseqLength={seq_length}\n", encoding="utf-8")
    for i in range(1, n_images + 1):
        (seq_dir / "img1" / f"{i:06d}.jpg").write_bytes(b"")


def test_repository_protocol_matches_agreed_split():
    protocol = load_protocol()
    assert protocol.sequences("tuning") == ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09"]
    assert protocol.sequences("final_eval") == ["MOT17-10", "MOT17-11", "MOT17-13"]
    assert not set(protocol.sequences("tuning")) & set(protocol.sequences("final_eval"))


def test_overlapping_splits_are_rejected(make_protocol):
    with pytest.raises(ProtocolError, match="nakładają"):
        make_protocol(tuning=("MOT17-02", "MOT17-04"), final_eval=("MOT17-04",))


def test_assert_in_split_blocks_final_sequences_during_tuning(make_protocol):
    protocol = make_protocol()
    protocol.assert_in_split(["MOT17-02-FRCNN", "MOT17-04"], "tuning")
    with pytest.raises(ProtocolError, match="MOT17-10"):
        protocol.assert_in_split(["MOT17-02", "MOT17-10-FRCNN"], "tuning")


def test_folder_and_base_names(make_protocol):
    protocol = make_protocol()
    assert protocol.folder_name("MOT17-02") == "MOT17-02-FRCNN"
    assert protocol.base_name("MOT17-02-FRCNN") == "MOT17-02"
    assert protocol.split_of("MOT17-10-FRCNN") == "final_eval"


def test_complete_sequence_passes_check(make_protocol):
    protocol = make_protocol()
    _write_sequence(protocol, "MOT17-02", n_images=4, seq_length=4)
    assert check_sequence_data(protocol, "MOT17-02") == []


def test_truncated_sequence_is_detected(make_protocol):
    protocol = make_protocol()
    _write_sequence(protocol, "MOT17-02", n_images=2, seq_length=2)
    problems = check_sequence_data(protocol, "MOT17-02")
    assert any("seqLength=2" in p for p in problems)
    assert any("2 obrazów" in p for p in problems)


def test_missing_sequence_blocks_run(make_protocol):
    protocol = make_protocol()
    with pytest.raises(ProtocolError, match="MOT17-04"):
        assert_data_ready(protocol, ["MOT17-04"])


def test_parse_porcelain_keeps_full_paths_and_ignores_outputs():
    status = (
        " M system/configs/protocol.yaml\n"
        "?? system/results/tune__x/run_config.yaml\n"
        "M  system/src/protocol.py\n"
        "R  system/old.py -> system/new.py\n"
        "?? system/configs/frozen/frozen_config.yaml"
    )
    assert parse_porcelain(status) == ["system/configs/protocol.yaml", "system/src/protocol.py", "system/new.py"]


def _cfg(**overrides):
    cfg = {
        "detection": {"model": "yolov8m.pt", "conf": 0.05},
        "sct_tracker": {"name": "Hybrid-SORT"},
        "reid": {"enabled": True, "extractor": "osnet"},
        "experiment": {"dataset": "mot17", "tracker_name": "a", "seq_name": "MOT17-02-FRCNN"},
        "datasets": {"mot17": {"split": "train", "sequences": ["MOT17-02-FRCNN"]}},
    }
    for section, values in overrides.items():
        cfg[section].update(values)
    return cfg


def test_fingerprint_ignores_bookkeeping_fields():
    a = _cfg()
    b = _cfg(experiment={"tracker_name": "b", "seq_name": "MOT17-10-FRCNN"}, datasets={})
    b["datasets"]["mot17"]["sequences"] = ["MOT17-10-FRCNN", "MOT17-11-FRCNN"]
    assert config_fingerprint(a) == config_fingerprint(b)


def test_fingerprint_changes_with_parameters():
    assert config_fingerprint(_cfg()) != config_fingerprint(_cfg(detection={"conf": 0.10}))


def test_fingerprint_without_reid_pairs_ablation_arms():
    with_reid = _cfg()
    without = _cfg(reid={"extractor": "none"})
    assert config_fingerprint(with_reid) != config_fingerprint(without)
    assert config_fingerprint(with_reid, include_reid=False) == config_fingerprint(without, include_reid=False)
