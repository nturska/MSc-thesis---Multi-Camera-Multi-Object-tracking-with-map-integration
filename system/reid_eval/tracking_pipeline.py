"""Etap 2: uruchomienie pojedynczej kombinacji YOLO × tracker × Re-ID."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_run, save_config
from main import run_sequence

logger = logging.getLogger(__name__)
SYSTEM_DIR = Path(__file__).resolve().parents[1]


def make_tracker_folder(dataset: str, tracker: str, reid_key: str) -> str:
    safe_t = tracker.replace(" ", "_").replace("/", "_")
    safe_r = reid_key.replace(" ", "_")
    return f"reid__{dataset}__{safe_t}__{safe_r}"


def prepare_experiment_config(
    base_experiment: dict[str, Any],
    *,
    dataset: str,
    seq_name: str | None,
    tracker: str,
    reid_key: str,
    detector: str = "yolov8m.pt",
    detection_conf: float = 0.05,
    tracker_folder: str | None = None,
    appearance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_experiment)
    cfg.setdefault("detection", {})
    cfg.setdefault("sct_tracker", {})
    cfg.setdefault("experiment", {})
    cfg.setdefault("reid", {})
    cfg.setdefault("appearance", {})

    cfg["detection"]["model"] = detector
    cfg["detection"]["conf"] = float(detection_conf)
    cfg["sct_tracker"]["name"] = tracker
    cfg["experiment"]["dataset"] = dataset
    if seq_name:
        cfg["experiment"]["seq_name"] = seq_name
    cfg["experiment"]["run_all_sequences"] = False
    folder = tracker_folder or make_tracker_folder(dataset, tracker, reid_key)
    cfg["experiment"]["tracker_name"] = folder

    if reid_key == "none" or tracker == "ByteTrack":
        cfg["reid"]["enabled"] = True
        cfg["reid"]["extractor"] = "none"
    else:
        cfg["reid"]["enabled"] = True
        cfg["reid"]["extractor"] = reid_key
        cfg["reid"]["benchmark_config"] = "configs/reid_benchmark.yaml"

    if appearance:
        cfg["appearance"].update(appearance)
        # zsynchronizuj progi w sekcjach trackerów
        for sec in ("deepocsort", "hybridsort", "botsort"):
            if sec in cfg and isinstance(cfg[sec], dict):
                cfg[sec].setdefault("appearance_thresh", appearance.get("appearance_thresh", 0.25))
                cfg[sec].setdefault("proximity_thresh", appearance.get("proximity_thresh", 0.5))
                cfg[sec].setdefault("alpha_fixed_emb", appearance.get("alpha_fixed_emb", 0.95))

    return cfg


def run_tracking_combination(
    *,
    dataset: str,
    seq_name: str | None,
    tracker: str,
    reid_key: str,
    experiment_yaml: Path | None = None,
    reid_bench: dict[str, Any] | None = None,
    max_frames: int | None = None,
    tracks_root: Path | None = None,
) -> dict[str, Any]:
    """
    Uruchamia main.run_sequence dla jednej kombinacji.
    Zwraca dict z folderem wyników, czasem wall-clock i ścieżkami.
    """
    base = load_config(str(experiment_yaml) if experiment_yaml else None)
    appearance = (reid_bench or {}).get("appearance", {})
    detector = (reid_bench or {}).get("detector", "yolov8m.pt")
    det_conf = float((reid_bench or {}).get("detection_conf", 0.05))
    folder = make_tracker_folder(dataset, tracker, reid_key)

    cfg = prepare_experiment_config(
        base,
        dataset=dataset,
        seq_name=seq_name,
        tracker=tracker,
        reid_key=reid_key,
        detector=detector,
        detection_conf=det_conf,
        tracker_folder=folder,
        appearance=appearance,
    )

    # tymczasowy config runtime
    tmp_cfg_path = SYSTEM_DIR / "configs" / f"_reid_runtime_{folder}.yaml"
    save_config(cfg, tmp_cfg_path)

    run_info = resolve_run(cfg, dataset=dataset, seq_name=seq_name)
    # nadpisz tracker_name w run_info
    run_info = dict(run_info)
    run_info["tracker_name"] = folder

    logger.info(
        "TRACK start dataset=%s seq=%s tracker=%s reid=%s folder=%s",
        dataset,
        run_info.get("seq_name"),
        tracker,
        reid_key,
        folder,
    )
    t0 = time.perf_counter()
    try:
        run_sequence(cfg, run_info, start_method_set=True, max_frames=max_frames)
        status = "ok"
        error = ""
    except Exception as exc:
        status = "error"
        error = str(exc)
        logger.exception("TRACK error: %s", exc)
    elapsed = time.perf_counter() - t0

    # opcjonalnie skopiuj wyniki do tracks_dir
    src = SYSTEM_DIR / "results" / folder
    if tracks_root is not None and src.exists():
        tracks_root.mkdir(parents=True, exist_ok=True)
        dest = tracks_root / folder
        if dest.exists():
            import shutil

            shutil.rmtree(dest)
        import shutil

        shutil.copytree(src, dest)

    return {
        "dataset": dataset,
        "seq_name": run_info.get("seq_name"),
        "tracker": tracker,
        "reid_extractor": reid_key,
        "tracker_folder": folder,
        "elapsed_s": elapsed,
        "status": status,
        "error": error,
        "runtime_config": str(tmp_cfg_path),
    }
