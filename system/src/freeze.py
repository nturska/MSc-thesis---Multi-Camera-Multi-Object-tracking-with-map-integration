"""
Zamrożona konfiguracja (wynik strojenia) i blokada jednokrotnej ewaluacji końcowej.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from src.config import resolve_detector_weights
from src.experiment_runner import RESULTS_DIR
from src.protocol import (
    SYSTEM_DIR,
    Protocol,
    ProtocolError,
    config_fingerprint,
    file_sha256,
    package_versions,
    utc_now,
)
from src.selection import CandidateSummary

FROZEN_DIR = SYSTEM_DIR / "configs" / "frozen"
DEFAULT_FROZEN_PATH = FROZEN_DIR / "frozen_config.yaml"
FINAL_DIR = RESULTS_DIR / "final"


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(SYSTEM_DIR))
    except ValueError:
        return str(path)


def clean_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Konfiguracja bez pól opisujących miejsce zapisu i listę sekwencji."""
    out = copy.deepcopy(cfg)
    exp = out.get("experiment", {})
    for key in ("tracker_name", "seq_name", "run_all_sequences"):
        exp.pop(key, None)
    out.get("datasets", {}).get("mot17", {}).pop("sequences", None)
    return out


def weights_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    det = resolve_detector_weights(cfg["detection"]["model"])
    det_path = SYSTEM_DIR / det
    out[det] = file_sha256(det_path) if det_path.is_file() else "not-found-locally"
    extractor = cfg.get("reid", {}).get("extractor")
    bench_rel = cfg.get("reid", {}).get("benchmark_config")
    if extractor not in (None, "none", "vit_legacy") and bench_rel:
        bench_path = SYSTEM_DIR / bench_rel
        with open(bench_path, encoding="utf-8") as f:
            bench = yaml.safe_load(f)
        out["reid_benchmark_config"] = file_sha256(bench_path)
        w = SYSTEM_DIR / bench["models"][extractor]["weights_path"]
        out[_rel(w)] = file_sha256(w) if w.is_file() else "not-found-locally"
    return out


def _summary(c: CandidateSummary) -> dict[str, Any]:
    return {
        "model": c.model,
        "tracker": c.tracker,
        "conf": c.conf,
        "reid": c.reid,
        "config_sha": c.config_sha,
        "run_folder": c.run_folder,
        **c.aggregate(),
    }


def build_frozen_document(
    *,
    config: dict[str, Any],
    winner: CandidateSummary,
    ranking: list[CandidateSummary],
    protocol: Protocol,
    tuning_csv: Path,
    git: dict[str, Any],
    reason: str | None = None,
) -> dict[str, Any]:
    cfg = clean_config(config)
    sha = config_fingerprint(cfg)
    if sha != winner.config_sha:
        raise ProtocolError(
            f"Konfiguracja z {winner.run_folder}/run_config.yaml ma hash {sha[:12]}, "
            f"a CSV wskazuje {winner.config_sha[:12]} — plik został zmieniony po przebiegu."
        )
    return {
        "frozen_id": sha[:12],
        "config_sha": sha,
        "config_sha_no_reid": config_fingerprint(cfg, include_reid=False),
        "created_at": utc_now(),
        "reason": reason,
        "selection": {
            "rule": protocol.selection,
            "split": "tuning",
            "sequences": protocol.sequences("tuning"),
            "n_candidates": len(ranking),
            "winner": {**_summary(winner), "per_sequence": winner.per_seq},
            "top": [_summary(c) for c in ranking[:5]],
        },
        "provenance": {
            "protocol_path": _rel(protocol.path),
            "protocol_sha256": protocol.sha256,
            "tuning_csv": _rel(tuning_csv),
            "tuning_csv_sha256": file_sha256(tuning_csv),
            "git": git,
            "packages": package_versions(),
            "weights_sha256": weights_hashes(cfg),
        },
        "config": cfg,
    }


def final_results_dir(frozen_id: str) -> Path:
    return FINAL_DIR / frozen_id


def write_frozen(doc: dict[str, Any], path: Path, *, force: bool, reason: str | None) -> None:
    if path.is_file():
        existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        existing_id = existing.get("frozen_id", "?")
        evaluated = (final_results_dir(existing_id) / "manifest.json").is_file()
        if not force:
            raise ProtocolError(
                f"{path} już istnieje (frozen_id={existing_id}). Ponowny wybór wymaga --force --reason."
            )
        if not reason:
            raise ProtocolError("--force wymaga --reason (powód zapisywany w pliku).")
        if evaluated:
            doc["previous_frozen_id_already_evaluated"] = existing_id
        archive = path.with_name(f"frozen_config.{existing_id}.yaml")
        path.replace(archive)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)


def load_frozen(path: Path, protocol: Protocol) -> dict[str, Any]:
    """Wczytuje zamrożoną konfigurację i sprawdza jej integralność oraz zgodność protokołu."""
    if not path.is_file():
        raise ProtocolError(f"Brak zamrożonej konfiguracji {path}. Uruchom najpierw: python run.py select-config")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    sha = config_fingerprint(doc["config"])
    if sha != doc["config_sha"]:
        raise ProtocolError(f"{path}: sekcja config została zmieniona po zamrożeniu (hash {sha[:12]} != {doc['config_sha'][:12]}).")
    if doc["provenance"]["protocol_sha256"] != protocol.sha256:
        raise ProtocolError(
            f"{protocol.path} zmienił się od zamrożenia konfiguracji — podział lub reguła wyboru "
            "nie są już te same. Przywróć plik albo powtórz strojenie."
        )
    return doc


def check_final_lock(out_dir: Path, *, force: bool, reason: str | None) -> list[dict[str, Any]]:
    """Zwraca historię prób; odmawia, gdy ewaluacja tej konfiguracji już się zakończyła."""
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    attempts = list(manifest.get("attempts", []))
    if manifest.get("status") == "completed":
        if not force:
            raise ProtocolError(
                f"Ewaluacja końcowa {out_dir.name} została już wykonana ({manifest.get('finished_at')}). "
                "Ponowne uruchomienie wymaga --force --reason i zostanie odnotowane w manifeście."
            )
        if not reason:
            raise ProtocolError("--force wymaga --reason.")
    return attempts


def write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
