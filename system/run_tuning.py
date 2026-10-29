#!/usr/bin/env python3
"""
Strojenie (etap 1): siatka detektor × tracker × conf × Re-ID na zbiorze strojenia.

Zbiór i siatka pochodzą z configs/protocol.yaml. Skrypt nie potrafi uruchomić
niczego na zbiorze ewaluacji końcowej. Każda konfiguracja: tracking wszystkich
sekwencji strojenia → jedno wywołanie TrackEval → wiersze per sekwencja i COMBINED
w results/tuning/per_sequence.csv. Przebiegi już policzone są pomijane (wznawianie).

Użycie (z katalogu system/):
  python run_tuning.py --dry-run
  python run_tuning.py --smoke                    # 1 konfiguracja z Re-ID, 1 sekwencja, 30 klatek
  python run_tuning.py                            # pełna siatka z protocol.yaml
  python run_tuning.py --models yolov8m.pt --trackers Hybrid-SORT --conf-values 0.05 0.10
"""

from __future__ import annotations

import argparse
import logging
import sys
from itertools import product
from pathlib import Path

from src.config import TRACKER_SOURCES, load_config
from src.experiment_runner import (
    Candidate,
    assert_no_foreign_runs,
    build_run_config,
    osnet_weights_missing,
    output_ids_of,
    run_config,
)
from src.protocol import SYSTEM_DIR, ProtocolError, assert_data_ready, git_info, load_protocol

DEFAULT_BASE_CONFIG = SYSTEM_DIR / "configs" / "experiment.yaml"
TUNING_DIR = SYSTEM_DIR / "results" / "tuning"
TUNING_CSV = TUNING_DIR / "per_sequence.csv"
SMOKE_CSV = TUNING_DIR / "per_sequence_smoke.csv"


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )


def build_candidates(models: list[str], trackers: list[str], confs: list[float], reids: list[str]) -> list[Candidate]:
    unknown = [t for t in trackers if t not in TRACKER_SOURCES]
    if unknown:
        raise ProtocolError(f"Nieznane trackery: {unknown}. Dostępne: {list(TRACKER_SOURCES)}")
    seen: dict[Candidate, None] = {}
    for m, t, c, r in product(models, trackers, confs, reids):
        seen.setdefault(Candidate.effective(m, t, c, r), None)
    return list(seen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strojenie na zbiorze strojenia (protocol.yaml)")
    parser.add_argument("--protocol", default=None, help="Ścieżka do protocol.yaml")
    parser.add_argument("--config", default=str(DEFAULT_BASE_CONFIG), help="Bazowy experiment.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--trackers", nargs="+", default=None)
    parser.add_argument("--conf-values", nargs="+", type=float, default=None)
    parser.add_argument("--reid", nargs="+", default=None, help="Ekstraktory Re-ID (np. osnet none)")
    parser.add_argument("--dry-run", action="store_true", help="Wypisz siatkę bez uruchamiania")
    parser.add_argument("--limit", type=int, default=None, help="Ogranicz liczbę konfiguracji (debug)")
    parser.add_argument("--smoke", action="store_true", help="1 konfiguracja, 1 sekwencja, 30 klatek; osobny CSV")
    parser.add_argument("--max-frames", type=int, default=None, help="Tylko z --smoke")
    args = parser.parse_args(argv)

    protocol = load_protocol(args.protocol)
    grid = protocol.tuning_grid
    models = args.models or list(grid["models"])
    trackers = args.trackers or list(grid["trackers"])
    confs = args.conf_values or [float(c) for c in grid["conf_values"]]
    reids = args.reid or list(grid.get("reid", ["osnet"]))
    seqs = protocol.sequences("tuning")

    candidates = build_candidates(models, trackers, confs, reids)
    max_frames = None
    csv_path = TUNING_CSV
    if args.smoke:
        with_reid = [c for c in candidates if c.reid != "none"]
        candidates = (with_reid or candidates)[:1]
        seqs = seqs[:1]
        max_frames = args.max_frames or 30
        csv_path = SMOKE_CSV
    elif args.max_frames is not None:
        parser.error("--max-frames jest dozwolone tylko z --smoke (strojenie liczy pełne sekwencje).")
    if args.limit is not None:
        candidates = candidates[: args.limit]

    setup_logging(TUNING_DIR / "tuning.log")
    logging.info("Protokół %s (sha %s)", protocol.path.name, protocol.sha256[:12])
    logging.info("Zbiór strojenia: %s", seqs)
    logging.info("Konfiguracji: %d | CSV: %s", len(candidates), csv_path)

    if args.dry_run:
        for i, c in enumerate(candidates, 1):
            logging.info("  %3d. %s | %s | conf=%.2f | reid=%s", i, c.model, c.tracker, c.conf, c.reid)
        return 0

    try:
        assert_data_ready(protocol, seqs)
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1
    if any(c.reid == "osnet" for c in candidates) and (missing := osnet_weights_missing()):
        logging.error("Brak wag OSNet: %s. Uruchom: python run.py reid-download-weights --models osnet", missing)
        return 1

    base = load_config(args.config)
    try:
        assert_no_foreign_runs(csv_path, output_ids_of(base))
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1
    git = git_info()
    if git["dirty"]:
        logging.warning("Niezatwierdzone zmiany w kodzie (zostaną odnotowane w CSV): %s", git["dirty_files"])

    failed = 0
    for i, cand in enumerate(candidates, 1):
        logging.info("=" * 72)
        logging.info("[%d/%d] %s | %s | conf=%.2f | reid=%s", i, len(candidates), cand.model, cand.tracker, cand.conf, cand.reid)
        cfg = build_run_config(base, protocol, cand)
        rows = run_config(
            cfg,
            protocol,
            split="tuning",
            seqs=seqs,
            stage="grid",
            prefix="smoke-tune" if args.smoke else "tune",
            csv_path=csv_path,
            git=git,
            max_frames=max_frames,
            status_ok="smoke" if args.smoke else "ok",
        )
        failed += any(r["status"] == "failed" for r in rows)

    logging.info("Zakończono strojenie: %d konfiguracji, nieudanych: %d. CSV: %s", len(candidates), failed, csv_path)
    if not args.smoke:
        logging.info("Następny krok: python run.py reid-ablation, potem python run.py select-config")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
