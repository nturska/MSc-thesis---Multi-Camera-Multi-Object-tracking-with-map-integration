"""Zamrożenie konfiguracji, wykrywanie zmian po zamrożeniu i blokada ewaluacji końcowej."""

from __future__ import annotations

import json

import pytest
import yaml

from src.config import load_config
from src.experiment_runner import Candidate, build_run_config
from src.freeze import build_frozen_document, check_final_lock, load_frozen, write_frozen, write_manifest
from src.protocol import SYSTEM_DIR, ProtocolError, config_fingerprint
from src.selection import CandidateSummary

BASE = load_config(SYSTEM_DIR / "configs" / "experiment.yaml")
GIT = {"commit": "deadbeef", "branch": "main", "dirty": False, "dirty_files": [], "trackeval_commit": "x"}


def _winner(cfg):
    return CandidateSummary(
        config_sha=config_fingerprint(cfg),
        config_sha_no_reid=config_fingerprint(cfg, include_reid=False),
        run_folder="tune__x",
        model="yolov8m.pt",
        tracker="Hybrid-SORT",
        conf=0.05,
        reid="none",
        stage="grid",
        per_seq={"MOT17-02": {"HOTA": 30.0, "DetA": 20.0, "AssA": 40.0, "MOTA": 25.0, "IDF1": 30.0, "IDSW": 10.0}},
    )


@pytest.fixture
def frozen_setup(make_protocol, tmp_path):
    protocol = make_protocol()
    cfg = build_run_config(BASE, protocol, Candidate("yolov8m.pt", "Hybrid-SORT", 0.05, "none"))
    cfg["experiment"]["tracker_name"] = "tune__x"
    tuning_csv = tmp_path / "per_sequence.csv"
    tuning_csv.write_text("seq\n", encoding="utf-8")
    winner = _winner(cfg)
    doc = build_frozen_document(config=cfg, winner=winner, ranking=[winner], protocol=protocol, tuning_csv=tuning_csv, git=GIT)
    return protocol, doc, tmp_path / "frozen_config.yaml"


def test_frozen_document_records_provenance(frozen_setup):
    _, doc, _ = frozen_setup
    assert doc["provenance"]["git"]["commit"] == "deadbeef"
    assert doc["selection"]["split"] == "tuning"
    assert "tracker_name" not in doc["config"]["experiment"]
    assert doc["frozen_id"] == doc["config_sha"][:12]


def test_roundtrip_and_integrity(frozen_setup):
    protocol, doc, path = frozen_setup
    write_frozen(doc, path, force=False, reason=None)
    assert load_frozen(path, protocol)["config_sha"] == doc["config_sha"]


def test_edited_frozen_config_is_rejected(frozen_setup):
    protocol, doc, path = frozen_setup
    write_frozen(doc, path, force=False, reason=None)
    tampered = yaml.safe_load(path.read_text(encoding="utf-8"))
    tampered["config"]["detection"]["conf"] = 0.25
    path.write_text(yaml.safe_dump(tampered, sort_keys=False), encoding="utf-8")
    with pytest.raises(ProtocolError, match="zmieniona po zamrożeniu"):
        load_frozen(path, protocol)


def test_changed_protocol_invalidates_freeze(frozen_setup, make_protocol):
    _, doc, path = frozen_setup
    write_frozen(doc, path, force=False, reason=None)
    other = make_protocol(tuning=("MOT17-02",), final_eval=("MOT17-04", "MOT17-10"), name="other.yaml")
    with pytest.raises(ProtocolError, match="zmienił się"):
        load_frozen(path, other)


def test_mismatched_run_config_is_rejected(frozen_setup, make_protocol, tmp_path):
    protocol = make_protocol()
    cfg = build_run_config(BASE, protocol, Candidate("yolov8m.pt", "Hybrid-SORT", 0.05, "none"))
    winner = _winner(cfg)
    cfg["detection"]["conf"] = 0.10
    with pytest.raises(ProtocolError, match="zmieniony po przebiegu"):
        build_frozen_document(config=cfg, winner=winner, ranking=[winner], protocol=protocol,
                              tuning_csv=tmp_path / "per_sequence.csv", git=GIT)


def test_overwriting_freeze_requires_force_and_reason(frozen_setup):
    _, doc, path = frozen_setup
    write_frozen(doc, path, force=False, reason=None)
    with pytest.raises(ProtocolError, match="--force"):
        write_frozen(doc, path, force=False, reason=None)
    with pytest.raises(ProtocolError, match="--reason"):
        write_frozen(doc, path, force=True, reason=None)
    write_frozen(doc, path, force=True, reason="nowa siatka")
    assert (path.parent / f"frozen_config.{doc['frozen_id']}.yaml").is_file()


def test_completed_final_eval_is_locked(tmp_path):
    out = tmp_path / "final" / "abc"
    assert check_final_lock(out, force=False, reason=None) == []
    write_manifest(out, {"status": "completed", "finished_at": "t", "attempts": [{"started_at": "t"}]})
    with pytest.raises(ProtocolError, match="już wykonana"):
        check_final_lock(out, force=False, reason=None)
    with pytest.raises(ProtocolError, match="--reason"):
        check_final_lock(out, force=True, reason=None)
    assert len(check_final_lock(out, force=True, reason="błąd TrackEval")) == 1


def test_interrupted_final_eval_can_resume(tmp_path):
    out = tmp_path / "final" / "abc"
    write_manifest(out, {"status": "started", "attempts": [{"started_at": "t"}]})
    assert json.loads((out / "manifest.json").read_text())["status"] == "started"
    assert len(check_final_lock(out, force=False, reason=None)) == 1
