#!/usr/bin/env python3
"""
Ablacja Re-ID (Tabela 4 / poprawna metodologia).

Cel
---
Udowodnić wpływ **samego** ekstraktora Re-ID (OSNet), bez zmiany trackera SCT.

Cztery przebiegi na lokalnym TEST_SEQ (sekwencje NIE używane do strojenia hiperparametrów):

  1) Hybrid-SORT  + Re-ID=none   (motion-only)
  2) Hybrid-SORT  + Re-ID=osnet
  3) Deep_OC-SORT + Re-ID=none   (motion-only)
  4) Deep_OC-SORT + Re-ID=osnet

Dla każdej pary (1↔2) i (3↔4) zamrażamy detektor, conf, IoU i pozostałe hiperparametry
trackera — jedyna różnica to `reid.extractor` (none vs osnet).

Po trackingu: jedno TrackEval COMBINED na wszystkich sekwencjach TEST → HOTA/MOTA/IDF1/IDSW/AssA/DetA
→ `results/reid_ablation/reid_ablation_results.csv`.

Użycie:
  python run.py reid-ablation
  python run.py reid-ablation --smoke
  python run.py reid-ablation --skip-track   # tylko eval + CSV z istniejących .txt
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_eval import run_evaluation
from run_grid_experiments import find_trackeval_metrics
from run_mot17_holdout_eval import (
    FROZEN_DETECTION_CONF,
    FROZEN_IOU_THRESHOLD,
    TEST_SEQ,
    VAL_SEQ,
    assert_gt_available,
    assert_predictions_present,
)
from src.config import load_config, save_config

SYSTEM_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SYSTEM_DIR / "configs" / "experiment.yaml"
OUT_DIR = SYSTEM_DIR / "results" / "reid_ablation"
SUMMARY_CSV = OUT_DIR / "reid_ablation_results.csv"

# Układ Tabeli 4 — stała kolejność wierszy.
ABLATION_RUNS: list[tuple[str, str]] = [
    ("Hybrid-SORT", "none"),
    ("Hybrid-SORT", "osnet"),
    ("Deep_OC-SORT", "none"),
    ("Deep_OC-SORT", "osnet"),
]

CSV_FIELDS = [
    "run_id",
    "tracker",
    "reid",
    "detector",
    "detection_conf",
    "iou_threshold",
    "hybridsort_det_thresh",
    "deepocsort_track_high_thresh",
    "config_fingerprint",
    "sequences",
    "tracker_folder",
    "HOTA",
    "MOTA",
    "IDF1",
    "IDSW",
    "AssA",
    "DetA",
    "status",
    "error",
]


def setup_logging() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUT_DIR / "reid_ablation.log", encoding="utf-8"),
        ],
        force=True,
    )


def make_folder(tracker: str, reid: str) -> str:
    safe_t = tracker.replace(" ", "_").replace("/", "_")
    return f"ablation__{safe_t}__{reid}"


def _metric_pct(metrics: dict[str, float], *keys: str) -> float | str:
    for k in keys:
        if k in metrics and metrics[k] is not None:
            v = float(metrics[k])
            # TrackEval: często ułamek 0–1; czasem już w %
            if abs(v) <= 1.5:
                return round(100.0 * v, 4)
            return round(v, 4)
    return ""


def frozen_tracker_snapshot(cfg: dict[str, Any]) -> dict[str, Any]:
    """Wyciąg hiperparametrów, które MUSZĄ być identyczne w obrębie pary none/osnet."""
    return {
        "detection.model": cfg.get("detection", {}).get("model"),
        "detection.conf": cfg.get("detection", {}).get("conf"),
        "detection.iou": cfg.get("detection", {}).get("iou"),
        "hybridsort": dict(cfg.get("hybridsort") or {}),
        "deepocsort": dict(cfg.get("deepocsort") or {}),
        "botsort_base_high": (cfg.get("botsort") or {}).get("track_high_thresh"),
        "botsort_match": (cfg.get("botsort") or {}).get("match_thresh"),
        "appearance": dict(cfg.get("appearance") or {}),
        "global_tracker": dict(cfg.get("global_tracker") or {}),
        "motion_validation.enabled": (cfg.get("motion_validation") or {}).get("enabled"),
    }


def config_fingerprint(snapshot: dict[str, Any]) -> str:
    blob = json.dumps(snapshot, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def build_ablation_config(
    base: dict[str, Any],
    *,
    tracker: str,
    reid: str,
    tracker_folder: str,
    detector: str,
    sequences: list[str],
) -> dict[str, Any]:
    """
    Buduje YAML przebiegu ablacji.

    Zamraża detektor + progi; zmienia wyłącznie:
      - sct_tracker.name
      - reid.extractor (none | osnet)
      - experiment.tracker_name (folder wyników)
    """
    cfg = copy.deepcopy(base)
    cfg.setdefault("detection", {})
    cfg.setdefault("sct_tracker", {})
    cfg.setdefault("experiment", {})
    cfg.setdefault("reid", {})
    cfg.setdefault("hybridsort", {})
    cfg.setdefault("boosttrackpp", {})
    cfg.setdefault("deepocsort", {})
    cfg.setdefault("datasets", {}).setdefault("mot17", {})

    # --- zamrożone (identyczne dla none i osnet) ---
    cfg["detection"]["model"] = detector
    cfg["detection"]["conf"] = float(FROZEN_DETECTION_CONF)
    cfg["hybridsort"]["iou_threshold"] = float(FROZEN_IOU_THRESHOLD)
    cfg["boosttrackpp"]["iou_threshold"] = float(FROZEN_IOU_THRESHOLD)

    # --- zmienne tylko w ablacji ---
    cfg["sct_tracker"]["name"] = tracker
    cfg["reid"]["enabled"] = True
    cfg["reid"]["extractor"] = reid
    if reid != "none":
        cfg["reid"]["benchmark_config"] = "configs/reid_benchmark.yaml"

    cfg["experiment"]["dataset"] = "mot17"
    cfg["experiment"]["tracker_name"] = tracker_folder
    cfg["experiment"]["run_all_sequences"] = False
    cfg["experiment"]["seq_name"] = sequences[0]
    cfg["datasets"]["mot17"]["split"] = "train"
    cfg["datasets"]["mot17"]["sequences"] = list(sequences)

    return cfg


def run_tracking(
    config_path: Path,
    seq_names: list[str],
    *,
    reid: str,
    max_frames: int | None,
) -> None:
    for i, seq in enumerate(seq_names, start=1):
        logging.info("  Tracking [%d/%d] %s (reid=%s)", i, len(seq_names), seq, reid)
        cmd = [
            sys.executable,
            str(SYSTEM_DIR / "main.py"),
            "--config",
            str(config_path),
            "--dataset",
            "mot17",
            "--seq",
            seq,
            "--reid",
            reid,
        ]
        if max_frames is not None:
            cmd.extend(["--max-frames", str(max_frames)])
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=str(SYSTEM_DIR), check=False)
        if result.returncode != 0:
            raise RuntimeError(f"main.py failed for {seq} reid={reid} (code={result.returncode})")
        logging.info("  ✓ %s in %.1fs", seq, time.perf_counter() - t0)


def eval_combined(tracker_folder: str, seq_names: list[str]) -> dict[str, float]:
    """Jedno wywołanie TrackEval z całą listą → poprawny wiersz COMBINED."""
    run_evaluation(
        config_path=str(OUT_DIR / "last_eval_config.yaml"),
        dataset="mot17",
        seq_name=list(seq_names),
        tracker_name=tracker_folder,
    )
    return find_trackeval_metrics(tracker_folder, "COMBINED")


def write_csv(rows: list[dict[str, Any]]) -> None:
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    logging.info("Zapisano tabelę ablacji: %s", SUMMARY_CSV)


def verify_pair_fingerprints(rows: list[dict[str, Any]]) -> None:
    """Dla Hybrid-SORT i Deep_OC-SORT fingerprint (bez Re-ID) musi być identyczny none↔osnet."""
    by_tracker: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_tracker.setdefault(r["tracker"], []).append(r)
    for tracker, group in by_tracker.items():
        fps = {r["reid"]: r["config_fingerprint"] for r in group}
        if "none" in fps and "osnet" in fps and fps["none"] != fps["osnet"]:
            raise RuntimeError(
                f"Ablacja niespójna dla {tracker}: fingerprint none={fps['none']} "
                f"!= osnet={fps['osnet']}. Hiperparametry poza Re-ID muszą być identyczne."
            )
        logging.info("Fingerprint OK [%s]: none==osnet==%s", tracker, fps.get("none"))


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Ablacja Re-ID: Hybrid/Deep × none/osnet na TEST_SEQ")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model", default=None, help="Detektor (domyślnie z YAML / yolov8m.pt)")
    parser.add_argument("--skip-track", action="store_true", help="Tylko TrackEval + CSV")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit klatek (smoke)")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Szybki test: max-frames=30, tylko pierwsza sekwencja TEST",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    base = load_config(args.config)
    detector = args.model or base.get("detection", {}).get("model", "yolov8m.pt")
    seqs = list(TEST_SEQ)
    max_frames = args.max_frames
    if args.smoke:
        seqs = [TEST_SEQ[0]]
        max_frames = max_frames or 30

    logging.info("VAL_SEQ (strojenie — NIE ewaluowane): %s", VAL_SEQ)
    logging.info("TEST_SEQ (ablacja): %s", seqs)
    logging.info(
        "Frozen: detection.conf=%.2f, iou_threshold=%.2f, detector=%s",
        FROZEN_DETECTION_CONF,
        FROZEN_IOU_THRESHOLD,
        detector,
    )
    logging.info("Przebiegi: %s", ABLATION_RUNS)

    if args.dry_run:
        for tracker, reid in ABLATION_RUNS:
            folder = make_folder(tracker, reid)
            logging.info("  → results/%s/data/*.txt", folder)
        logging.info("[dry-run] Koniec.")
        return 0

    assert_gt_available(seqs)

    rows: list[dict[str, Any]] = []
    for run_id, (tracker, reid) in enumerate(ABLATION_RUNS, start=1):
        folder = make_folder(tracker, reid)
        cfg = build_ablation_config(
            base,
            tracker=tracker,
            reid=reid,
            tracker_folder=folder,
            detector=detector,
            sequences=seqs,
        )
        snap = frozen_tracker_snapshot(cfg)
        fp = config_fingerprint(snap)

        run_dir = SYSTEM_DIR / "results" / folder
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = run_dir / "ablation_config.yaml"
        save_config(cfg, cfg_path)
        # Wspólny wskaźnik dla run_evaluation (GT split z YAML)
        save_config(cfg, OUT_DIR / "last_eval_config.yaml")
        (run_dir / "frozen_snapshot.json").write_text(
            json.dumps({"fingerprint": fp, "snapshot": snap, "reid": reid, "tracker": tracker}, indent=2),
            encoding="utf-8",
        )

        logging.info("=" * 64)
        logging.info(
            "RUN %d/%d | tracker=%s | reid=%s | folder=%s | fp=%s",
            run_id,
            len(ABLATION_RUNS),
            tracker,
            reid,
            folder,
            fp,
        )
        logging.info(
            "  Jedyna zamierzona różnica vs sibling: reid.extractor=%s "
            "(SCT appearance + GlobalTracker visual cost).",
            reid,
        )

        status = "ok"
        error = ""
        metrics: dict[str, float] = {}
        try:
            if not args.skip_track:
                run_tracking(cfg_path, seqs, reid=reid, max_frames=max_frames)
            else:
                logging.info("  --skip-track: pomijam main.py")
            assert_predictions_present(folder, seqs)
            logging.info("  TrackEval COMBINED (%d seq)…", len(seqs))
            metrics = eval_combined(folder, seqs)
            if not metrics:
                status = "eval_missing_metrics"
                error = "Brak pedestrian_summary / detailed dla COMBINED"
        except Exception as exc:
            status = "failed"
            error = str(exc)
            logging.exception("RUN %d nieudany", run_id)

        row = {
            "run_id": run_id,
            "tracker": tracker,
            "reid": reid,
            "detector": detector,
            "detection_conf": FROZEN_DETECTION_CONF,
            "iou_threshold": FROZEN_IOU_THRESHOLD,
            "hybridsort_det_thresh": (cfg.get("hybridsort") or {}).get("det_thresh", ""),
            "deepocsort_track_high_thresh": (cfg.get("deepocsort") or {}).get("track_high_thresh", ""),
            "config_fingerprint": fp,
            "sequences": ";".join(seqs),
            "tracker_folder": folder,
            "HOTA": _metric_pct(metrics, "HOTA", "HOTA___AUC"),
            "MOTA": _metric_pct(metrics, "MOTA"),
            "IDF1": _metric_pct(metrics, "IDF1"),
            "IDSW": metrics.get("IDSW", ""),
            "AssA": _metric_pct(metrics, "AssA"),
            "DetA": _metric_pct(metrics, "DetA"),
            "status": status,
            "error": error,
        }
        rows.append(row)
        logging.info(
            "  → HOTA=%s MOTA=%s IDF1=%s IDSW=%s status=%s",
            row["HOTA"],
            row["MOTA"],
            row["IDF1"],
            row["IDSW"],
            status,
        )

    verify_pair_fingerprints(rows)
    write_csv(rows)

    logging.info("")
    logging.info("Podsumowanie (Tabela 4):")
    logging.info(
        "  %-14s %-8s %8s %8s %8s %8s",
        "Tracker",
        "Re-ID",
        "HOTA",
        "MOTA",
        "IDF1",
        "IDSW",
    )
    for r in rows:
        logging.info(
            "  %-14s %-8s %8s %8s %8s %8s",
            r["tracker"],
            r["reid"],
            r["HOTA"],
            r["MOTA"],
            r["IDF1"],
            r["IDSW"],
        )
    logging.info("CSV: %s", SUMMARY_CSV)
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
