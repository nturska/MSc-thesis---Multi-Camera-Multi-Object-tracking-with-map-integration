#!/usr/bin/env python3
"""
Wybór i zamrożenie konfiguracji na podstawie wyłącznie wyników ze zbioru strojenia.

Czyta results/tuning/per_sequence.csv (etap 1 + ablacja Re-ID), rankuje konfiguracje
regułą z protocol.yaml (selection) i zapisuje:
  results/tuning/tuning_ranking.csv         — wszystkie kompletne konfiguracje, per sekwencja
  results/tuning/tuning_table.tex           — najlepszy conf dla każdej pary detektor–tracker–Re-ID
  configs/frozen/frozen_config.yaml         — pełna konfiguracja + hash commita, danych i wag

Użycie (z katalogu system/):
  python select_config.py
  python select_config.py --force --reason "dodano BoostTrack++ do siatki"
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

from src.config import load_config
from src.freeze import DEFAULT_FROZEN_PATH, build_frozen_document, write_frozen
from src.experiment_runner import assert_no_foreign_runs, output_ids_of, read_rows
from src.protocol import SYSTEM_DIR, ProtocolError, git_info, load_protocol
from src.selection import best_per_group, rank, summarize, tuning_table_tex

DEFAULT_BASE_CONFIG = SYSTEM_DIR / "configs" / "experiment.yaml"
TUNING_DIR = SYSTEM_DIR / "results" / "tuning"
TUNING_CSV = TUNING_DIR / "per_sequence.csv"


def write_ranking(path: Path, ranked, seqs: list[str]) -> None:
    fields = ["rank", "model", "tracker", "conf", "reid", "stage",
              *[f"HOTA_{s}" for s in seqs],
              "mean_HOTA", "mean_DetA", "mean_AssA", "mean_MOTA", "mean_IDF1", "sum_IDSW",
              "COMBINED_HOTA", "config_sha", "run_folder"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, c in enumerate(ranked, 1):
            writer.writerow({
                "rank": i,
                "model": c.model,
                "tracker": c.tracker,
                "conf": f"{c.conf:.2f}",
                "reid": c.reid,
                "stage": c.stage,
                **{f"HOTA_{s}": c.per_seq[s]["HOTA"] for s in seqs},
                **c.aggregate(),
                "COMBINED_HOTA": c.combined.get("HOTA", ""),
                "config_sha": c.config_sha,
                "run_folder": c.run_folder,
            })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wybór i zamrożenie konfiguracji (tylko zbiór strojenia)")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--tuning-csv", default=str(TUNING_CSV))
    parser.add_argument("--out", default=str(DEFAULT_FROZEN_PATH))
    parser.add_argument("--force", action="store_true", help="Nadpisz istniejące zamrożenie (wymaga --reason)")
    parser.add_argument("--reason", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
    protocol = load_protocol(args.protocol)
    tuning_csv = Path(args.tuning_csv)
    seqs = protocol.sequences("tuning")

    try:
        assert_no_foreign_runs(tuning_csv, output_ids_of(load_config(DEFAULT_BASE_CONFIG)))
        candidates, incomplete = summarize(read_rows(tuning_csv), protocol, "tuning")
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1
    for msg in incomplete:
        logging.warning("Pominięto niekompletną konfigurację: %s", msg)
    if not candidates:
        logging.error("Brak kompletnych konfiguracji w %s. Uruchom najpierw run_tuning.py.", tuning_csv)
        return 1

    ranked = rank(candidates, protocol.selection)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    write_ranking(TUNING_DIR / "tuning_ranking.csv", ranked, seqs)
    best = best_per_group([c for c in ranked if c.stage == "grid"], ("model", "tracker", "reid"))
    (TUNING_DIR / "tuning_table.tex").write_text(tuning_table_tex(best, seqs), encoding="utf-8")

    winner = ranked[0]
    config = load_config(SYSTEM_DIR / "results" / winner.run_folder / "run_config.yaml")
    try:
        doc = build_frozen_document(
            config=config,
            winner=winner,
            ranking=ranked,
            protocol=protocol,
            tuning_csv=tuning_csv,
            git=git_info(),
            reason=args.reason,
        )
        write_frozen(doc, Path(args.out), force=args.force, reason=args.reason)
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1

    logging.info("Ranking (top 5, średnia %s po %s):", protocol.selection.get("metric", "HOTA"), ", ".join(seqs))
    for i, c in enumerate(ranked[:5], 1):
        logging.info("  %d. %-12s %-13s conf=%.2f reid=%-6s HOTA=%.2f IDF1=%.2f", i, c.model, c.tracker, c.conf, c.reid, c.mean("HOTA"), c.mean("IDF1"))
    logging.info("Zamrożono: %s (frozen_id=%s)", args.out, doc["frozen_id"])
    logging.info("Następny krok: python run.py final-eval --reid-ablation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
