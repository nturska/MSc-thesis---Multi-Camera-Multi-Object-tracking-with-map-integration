#!/usr/bin/env python3
"""
Holdout ewaluacja MOT17 (lokalny VAL / TEST wewnątrz publicznego train).

Metodologia
-----------
VAL_SEQ (02, 04) służy wyłącznie do doboru hiperparametrów (poza tym skryptem).
Tutaj przyjmujemy już **zamrożone** wartości i uruchamiamy tracking + TrackEval
wyłącznie na TEST_SEQ (05, 09, 10, 11, 13).

Dlaczego jeden `run_eval` z całą listą TEST_SEQ?
  TrackEval liczy wiersz COMBINED tylko dla sekwencji przekazanych w jednym
  wywołaniu. Osobne `eval` per sekwencja nadpisuje summary i psuje uśrednienie.

Mapowanie „det_thresh=0.05” z pracy / gridu → w tym repo to detection.conf (YOLO),
nie hybridsort.det_thresh (ten zostaje 0.6 jak w paperze).

Użycie (z katalogu system/):
  python run_mot17_holdout_eval.py --tracker Hybrid-SORT --model yolov8m.pt
  python run.py mot17-holdout --tracker Deep_OC-SORT --model yolov8m.pt
  python run.py mot17-holdout --skip-track   # tylko TrackEval na istniejących .txt
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_eval import run_evaluation
from run_grid_experiments import find_trackeval_metrics, sanitize_tracker_folder
from src.config import TRACKER_SOURCES, load_config, save_config

SYSTEM_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SYSTEM_DIR / "configs" / "experiment.yaml"

# ---------------------------------------------------------------------------
# Podział sekwencji MOT17/train (publiczne GT)
# ---------------------------------------------------------------------------
# VAL: dobór hiperparametrów (nie ewaluujemy tu wyników końcowych).
VAL_SEQ = ["MOT17-02-FRCNN", "MOT17-04-FRCNN"]

# TEST: lokalny holdout — raportowane HOTA / MOTA / IDF1 (COMBINED).
TEST_SEQ = [
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
]

# Zamrożone optymalne parametry wybrane na VAL_SEQ (nie tunuj ponownie na TEST).
FROZEN_DETECTION_CONF = 0.05  # YOLO conf  (== „det_thresh” w nomenklaturze gridu)
FROZEN_IOU_THRESHOLD = 0.30  # Hybrid-SORT / BoostTrack++ association IoU


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def build_holdout_config(
    base: dict[str, Any],
    *,
    model: str,
    tracker: str,
    tracker_folder: str,
) -> dict[str, Any]:
    """Kopia YAML z zamrożonymi progami i nazwą folderu wyników holdout."""
    cfg = copy.deepcopy(base)
    cfg.setdefault("detection", {})
    cfg.setdefault("sct_tracker", {})
    cfg.setdefault("experiment", {})
    cfg.setdefault("hybridsort", {})
    cfg.setdefault("boosttrackpp", {})
    cfg.setdefault("datasets", {}).setdefault("mot17", {})

    cfg["detection"]["model"] = model
    cfg["detection"]["conf"] = FROZEN_DETECTION_CONF

    # IoU asocjacji — zamrożone z VAL (istotne dla lokalnych trackerów).
    cfg["hybridsort"]["iou_threshold"] = FROZEN_IOU_THRESHOLD
    cfg["boosttrackpp"]["iou_threshold"] = FROZEN_IOU_THRESHOLD

    cfg["sct_tracker"]["name"] = tracker
    cfg["experiment"]["dataset"] = "mot17"
    cfg["experiment"]["tracker_name"] = tracker_folder
    cfg["experiment"]["run_all_sequences"] = False
    # Pierwsza sekwencja TEST jako domyślna; i tak i tak wołamy --seq per run.
    cfg["experiment"]["seq_name"] = TEST_SEQ[0]

    # Lista sekwencji w YAML = TEST (nie VAL) — unikamy przypadkowego run --all na VAL.
    cfg["datasets"]["mot17"]["sequences"] = list(TEST_SEQ)
    cfg["datasets"]["mot17"]["split"] = "train"

    return cfg


def assert_gt_available(seq_names: list[str]) -> None:
    """Sprawdza, że GT leży w data/MOT17/train/{seq}/gt/gt.txt."""
    missing: list[str] = []
    for seq in seq_names:
        gt = SYSTEM_DIR / "data" / "MOT17" / "train" / seq / "gt" / "gt.txt"
        if not gt.is_file():
            missing.append(str(gt))
    if missing:
        raise FileNotFoundError(
            "Brak GT dla sekwencji TEST. Oczekiwane pliki:\n  "
            + "\n  ".join(missing)
            + "\nUruchom: python run.py download-data"
        )


def assert_predictions_present(tracker_folder: str, seq_names: list[str]) -> None:
    missing: list[str] = []
    data_dir = SYSTEM_DIR / "results" / tracker_folder / "data"
    for seq in seq_names:
        path = data_dir / f"{seq}.txt"
        if not path.is_file():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Brak predykcji MOT. Oczekiwane:\n  "
            + "\n  ".join(missing)
            + "\nUruchom holdout bez --skip-track albo najpierw wygeneruj .txt."
        )


def run_tracking_test_seqs(
    config_path: Path,
    seq_names: list[str],
    *,
    max_frames: int | None,
) -> None:
    for i, seq in enumerate(seq_names, start=1):
        logging.info("=== Tracking [%d/%d] %s ===", i, len(seq_names), seq)
        cmd = [
            sys.executable,
            str(SYSTEM_DIR / "main.py"),
            "--config",
            str(config_path),
            "--dataset",
            "mot17",
            "--seq",
            seq,
        ]
        if max_frames is not None:
            cmd.extend(["--max-frames", str(max_frames)])
        logging.info("  → %s", " ".join(cmd))
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=str(SYSTEM_DIR), check=False)
        elapsed = time.perf_counter() - t0
        if result.returncode != 0:
            raise RuntimeError(f"main.py nieudany dla {seq} (kod {result.returncode})")
        logging.info("  ✓ %s w %.1fs", seq, elapsed)


def write_summary_csv(
    out_path: Path,
    *,
    model: str,
    tracker: str,
    tracker_folder: str,
    metrics: dict[str, float],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Model",
        "Tracker",
        "TrackerFolder",
        "Split",
        "Sequences",
        "DetectionConf",
        "IouThreshold",
        "HOTA",
        "MOTA",
        "IDF1",
        "IDSW",
        "AssA",
        "DetA",
    ]
    row = {
        "Model": model,
        "Tracker": tracker,
        "TrackerFolder": tracker_folder,
        "Split": "TEST_SEQ",
        "Sequences": ";".join(TEST_SEQ),
        "DetectionConf": FROZEN_DETECTION_CONF,
        "IouThreshold": FROZEN_IOU_THRESHOLD,
        "HOTA": metrics.get("HOTA", metrics.get("HOTA___AUC", "")),
        "MOTA": metrics.get("MOTA", ""),
        "IDF1": metrics.get("IDF1", ""),
        "IDSW": metrics.get("IDSW", ""),
        "AssA": metrics.get("AssA", ""),
        "DetA": metrics.get("DetA", ""),
    }
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    logging.info("Zapisano podsumowanie: %s", out_path)


def print_combined_metrics(metrics: dict[str, float]) -> None:
    hota = metrics.get("HOTA", metrics.get("HOTA___AUC"))
    mota = metrics.get("MOTA")
    idf1 = metrics.get("IDF1")

    def _fmt(v: float | None) -> str:
        if v is None:
            return "n/a"
        # TrackEval często zwraca ułamki 0–1; jeśli >1.5 traktujemy jako już %.
        if abs(v) <= 1.5:
            return f"{100.0 * v:.2f}%"
        return f"{v:.2f}"

    logging.info("")
    logging.info("=" * 60)
    logging.info("HOLD OUT TEST_SEQ — metryki COMBINED (uśrednienie TrackEval)")
    logging.info("  sekwencje: %s", ", ".join(TEST_SEQ))
    logging.info("  HOTA = %s", _fmt(hota if isinstance(hota, float) else None))
    logging.info("  MOTA = %s", _fmt(mota if isinstance(mota, float) else None))
    logging.info("  IDF1 = %s", _fmt(idf1 if isinstance(idf1, float) else None))
    logging.info("  (VAL_SEQ=%s — NIE ewaluowane tutaj)", ", ".join(VAL_SEQ))
    logging.info("=" * 60)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(
        description="MOT17 holdout: zamrożone parametry z VAL → ewaluacja tylko na TEST_SEQ",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Bazowy experiment.yaml")
    parser.add_argument("--model", default=None, help="Wagi detektora (domyślnie z YAML)")
    parser.add_argument(
        "--tracker",
        default=None,
        help=f"Nazwa SCT (np. Hybrid-SORT). Znane: {', '.join(TRACKER_SOURCES)}",
    )
    parser.add_argument(
        "--skip-track",
        action="store_true",
        help="Pomiń tracking — tylko TrackEval na istniejących results/.../data/*.txt",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit klatek (smoke); domyślnie cała sekwencja",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pokaż plan (config + ścieżki) bez uruchamiania trackingu/eval",
    )
    args = parser.parse_args(argv)

    base = load_config(args.config)
    model = args.model or base.get("detection", {}).get("model", "yolov8m.pt")
    tracker = args.tracker or base.get("sct_tracker", {}).get("name", "Hybrid-SORT")

    if tracker not in TRACKER_SOURCES:
        logging.error("Nieznany tracker '%s'. Dostępne: %s", tracker, list(TRACKER_SOURCES))
        return 1

    # Prefiks holdout__ — nie koliduje z wynikami gridu / MGR_Tracker.
    tracker_folder = f"holdout__{sanitize_tracker_folder(model, tracker)}"
    cfg = build_holdout_config(base, model=model, tracker=tracker, tracker_folder=tracker_folder)

    out_root = SYSTEM_DIR / "results" / tracker_folder
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_config = out_root / "holdout_config.yaml"
    save_config(cfg, tmp_config)

    logging.info("VAL_SEQ (tylko dokumentacja / freeze): %s", VAL_SEQ)
    logging.info("TEST_SEQ (tracking + eval):           %s", TEST_SEQ)
    logging.info(
        "Frozen: detection.conf=%.2f, iou_threshold=%.2f",
        FROZEN_DETECTION_CONF,
        FROZEN_IOU_THRESHOLD,
    )
    logging.info("Model=%s | Tracker=%s | folder=results/%s", model, tracker, tracker_folder)
    logging.info("Temp config: %s", tmp_config)
    logging.info(
        "Oczekiwane predykcje:\n  %s",
        "\n  ".join(str(out_root / "data" / f"{s}.txt") for s in TEST_SEQ),
    )

    if args.dry_run:
        logging.info("[dry-run] Koniec — nic nie uruchomiono.")
        return 0

    assert_gt_available(TEST_SEQ)

    if not args.skip_track:
        run_tracking_test_seqs(tmp_config, TEST_SEQ, max_frames=args.max_frames)
    else:
        logging.info("--skip-track: pomijam main.py")

    assert_predictions_present(tracker_folder, TEST_SEQ)

    # Jedno wywołanie TrackEval z całą listą → poprawny wiersz COMBINED.
    logging.info("=== TrackEval COMBINED na %d sekwencjach TEST ===", len(TEST_SEQ))
    run_evaluation(
        config_path=str(tmp_config),
        dataset="mot17",
        seq_name=list(TEST_SEQ),
        tracker_name=tracker_folder,
    )

    metrics = find_trackeval_metrics(tracker_folder, "COMBINED")
    if not metrics:
        logging.error(
            "Nie znaleziono metryk TrackEval w results/%s "
            "(pedestrian_summary.txt / pedestrian_detailed.csv).",
            tracker_folder,
        )
        return 1

    print_combined_metrics(metrics)
    write_summary_csv(
        out_root / "holdout_test_summary.csv",
        model=model,
        tracker=tracker,
        tracker_folder=tracker_folder,
        metrics=metrics,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
