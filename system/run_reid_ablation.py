#!/usr/bin/env python3
"""
Ablacja Re-ID (etap 2 strojenia): ten sam tracker bez Re-ID i z OSNet.

Dla każdego trackera z protocol.yaml (reid_ablation.trackers) bierze najlepszy przebieg
tego trackera z etapu 1 (z ekstraktorem reid_ablation.extractor) i uruchamia jego
bliźniaka z `reid: none`. Bliźniak powstaje z dokładnie tego samego run_config.yaml —
zmienia się wyłącznie sekcja `reid`, co sprawdza wspólny `config_sha_no_reid`.
Wariant `none` wyłącza wygląd zarówno w trackerze SCT, jak i w GlobalTracker.

Wyniki trafiają do results/tuning/per_sequence.csv (stage=reid_ablation), więc select-config
może wybrać wariant z Re-ID albo bez niego. Raport: results/tuning/reid_ablation.{csv,tex}.

Użycie (z katalogu system/):
  python run_reid_ablation.py                       # po run_tuning.py
  python run_reid_ablation.py --model yolov8m.pt --conf 0.05   # jawny detektor/conf
  python run_reid_ablation.py --report-only
  python run_reid_ablation.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any

from src.config import load_config
from src.experiment_runner import (
    TRACKERS_WITHOUT_REID,
    Candidate,
    assert_no_foreign_runs,
    build_run_config,
    osnet_weights_missing,
    output_ids_of,
    read_rows,
    run_config,
    set_reid,
)
from src.protocol import SYSTEM_DIR, Protocol, ProtocolError, assert_data_ready, config_fingerprint, git_info, load_protocol
from src.selection import ablation_rows, ablation_table_tex, pair_reid_ablation, rank, summarize

DEFAULT_BASE_CONFIG = SYSTEM_DIR / "configs" / "experiment.yaml"
TUNING_DIR = SYSTEM_DIR / "results" / "tuning"
TUNING_CSV = TUNING_DIR / "per_sequence.csv"
SMOKE_CSV = TUNING_DIR / "per_sequence_smoke.csv"


def setup_logging() -> None:
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(TUNING_DIR / "reid_ablation.log", encoding="utf-8")],
        force=True,
    )


def reference_config(protocol: Protocol, tracker: str, extractor: str) -> dict[str, Any]:
    """run_config.yaml najlepszego przebiegu (wg reguły wyboru) danego trackera z danym ekstraktorem."""
    candidates, _ = summarize(read_rows(TUNING_CSV), protocol, "tuning")
    pool = [c for c in candidates if c.tracker == tracker and c.reid == extractor]
    if not pool:
        raise ProtocolError(
            f"Brak przebiegów {tracker} z reid={extractor} na zbiorze strojenia. "
            "Uruchom najpierw run_tuning.py albo podaj --model i --conf."
        )
    best = rank(pool, protocol.selection)[0]
    cfg = load_config(SYSTEM_DIR / "results" / best.run_folder / "run_config.yaml")
    if config_fingerprint(cfg) != best.config_sha:
        raise ProtocolError(f"{best.run_folder}/run_config.yaml nie zgadza się z hashem w CSV.")
    logging.info("  Referencja %s: %s (conf=%.2f, HOTA=%.2f)", tracker, best.model, best.conf, best.mean("HOTA"))
    return cfg


def write_report(protocol: Protocol, trackers: list[str], extractor: str) -> int:
    candidates, _ = summarize(read_rows(TUNING_CSV), protocol, "tuning")
    pairs = [p for p in pair_reid_ablation(candidates, extractor) if p.tracker in trackers]
    if not pairs:
        logging.error("Brak kompletnych par none/%s w %s.", extractor, TUNING_CSV)
        return 1
    rows = ablation_rows(pairs)
    out_csv = TUNING_DIR / "reid_ablation.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tex = ablation_table_tex(pairs, "zbiorze strojenia (" + ", ".join(protocol.sequences("tuning")) + ")", "tab:reid_ablacja_strojenie")
    (TUNING_DIR / "reid_ablation.tex").write_text(tex, encoding="utf-8")

    logging.info("Ablacja Re-ID (średnie po sekwencjach strojenia):")
    logging.info("  %-14s %-10s %8s %8s %8s %8s", "Tracker", "Re-ID", "HOTA", "AssA", "IDF1", "IDSW")
    for p in pairs:
        for name, c in (("none", p.without), (extractor, p.with_reid)):
            logging.info("  %-14s %-10s %8.2f %8.2f %8.2f %8d", p.tracker, name, c.mean("HOTA"), c.mean("AssA"), c.mean("IDF1"), int(c.total("IDSW")))
    logging.info("Zapisano: %s, %s", out_csv, TUNING_DIR / "reid_ablation.tex")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ablacja Re-ID na zbiorze strojenia: ten sam tracker none vs ekstraktor")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--config", default=str(DEFAULT_BASE_CONFIG), help="Bazowy YAML (tylko z --model/--conf)")
    parser.add_argument("--trackers", nargs="+", default=None)
    parser.add_argument("--extractor", default=None, help="Domyślnie reid_ablation.extractor z protokołu")
    parser.add_argument("--model", default=None, help="Jawny detektor (zamiast najlepszego z etapu 1)")
    parser.add_argument("--conf", type=float, default=None, help="Jawny próg conf (razem z --model)")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="1 sekwencja, 30 klatek, osobny CSV, bez raportu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    setup_logging()
    protocol = load_protocol(args.protocol)
    trackers = args.trackers or list(protocol.reid_ablation.get("trackers", []))
    extractor = (args.extractor or protocol.reid_ablation.get("extractor", "osnet")).lower()
    bad = [t for t in trackers if t in TRACKERS_WITHOUT_REID]
    if bad:
        logging.error("Trackery %s nie używają Re-ID — ablacja nie ma sensu.", bad)
        return 1
    if (args.model is None) != (args.conf is None):
        parser.error("--model i --conf podaje się razem.")
    if args.smoke and args.model is None:
        args.model = protocol.tuning_grid["models"][0]
        args.conf = float(protocol.tuning_grid["conf_values"][0])
    try:
        assert_no_foreign_runs(TUNING_CSV, output_ids_of(load_config(args.config)))
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1

    if args.report_only:
        return write_report(protocol, trackers, extractor)

    seqs = protocol.sequences("tuning")
    if args.smoke:
        seqs = seqs[:1]
    logging.info("Ablacja Re-ID | trackery=%s | none vs %s | sekwencje=%s", trackers, extractor, seqs)

    plan: list[tuple[str, dict[str, Any]]] = []
    for tracker in trackers:
        if args.model is not None:
            ref = build_run_config(load_config(args.config), protocol, Candidate.effective(args.model, tracker, args.conf, extractor))
        else:
            ref = reference_config(protocol, tracker, extractor)
        for arm in (extractor, "none"):
            cfg = dict(ref)
            cfg["reid"] = dict(ref.get("reid", {}))
            set_reid(cfg, arm)
            plan.append((f"{tracker}/{arm}", cfg))

    sha_by_tracker: dict[str, set[str]] = {}
    for label, cfg in plan:
        sha_by_tracker.setdefault(label.split("/")[0], set()).add(config_fingerprint(cfg, include_reid=False))
    for tracker, shas in sha_by_tracker.items():
        if len(shas) != 1:
            raise ProtocolError(f"Ramiona ablacji {tracker} różnią się czymś poza sekcją reid.")

    if args.dry_run:
        for label, cfg in plan:
            logging.info("  %s | %s conf=%.2f | sha=%s", label, cfg["detection"]["model"], cfg["detection"]["conf"], config_fingerprint(cfg)[:12])
        return 0

    try:
        assert_data_ready(protocol, seqs)
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1
    if extractor == "osnet" and (missing := osnet_weights_missing()):
        logging.error("Brak wag OSNet: %s. Uruchom: python run.py reid-download-weights --models osnet", missing)
        return 1

    git = git_info()
    failed = 0
    for label, cfg in plan:
        logging.info("=" * 72)
        logging.info("%s", label)
        rows = run_config(
            cfg,
            protocol,
            split="tuning",
            seqs=seqs,
            stage="reid_ablation",
            prefix="smoke-tune" if args.smoke else "tune",
            csv_path=SMOKE_CSV if args.smoke else TUNING_CSV,
            git=git,
            max_frames=30 if args.smoke else None,
            status_ok="smoke" if args.smoke else "ok",
        )
        failed += any(r["status"] == "failed" for r in rows)

    if args.smoke:
        logging.info("Smoke zakończony (nieudanych: %d). Raport generuje się tylko dla pełnych przebiegów.", failed)
        return 0 if failed == 0 else 1
    if failed:
        logging.error("Nieudanych przebiegów: %d — raport niepełny.", failed)
    return write_report(protocol, trackers, extractor) or (1 if failed else 0)


if __name__ == "__main__":
    raise SystemExit(main())
