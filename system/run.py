#!/usr/bin/env python3
"""
run.py -- pojedynczy punkt wejścia do systemu śledzenia oraz wszystkich eksperymentów
opisanych w pracy dyplomowej (dobór modelu/trackera, ewaluacja Re-ID, główny system MTMC).

Użycie:
    python run.py <komenda> [argumenty specyficzne dla komendy]
    python run.py <komenda> --help        # pełna lista flag danej komendy

Dostępne komendy (w kolejności typowego przepływu pracy):

  Przygotowanie środowiska
    download-data            Pobiera zbiory MOT17 / WILDTRACK z Hugging Face Hub (wymaga HF_TOKEN w .env)
    calibrate                 Interaktywna kalibracja kamery (wyznaczenie macierzy homografii)
    reid-download-weights     Pobiera wagi modeli Re-ID (domyślnie: OSNet)
    test                      Uruchamia testy jednostkowe (pytest)

  Etap 1: dobór modelu detekcji i trackera SCT (rozdział 3 pracy)
    grid-search               Grid search: detektor x tracker SCT x sekwencja x próg conf
    select-threshold          Wybiera optymalny próg conf per kombinacja (na podstawie
                               wyników grid-search) -- odtwarza główną tabelę wyników rozdz. 3
    mot17-holdout             Holdout MOT17: zamrożone parametry z VAL (02/04), ewaluacja
                               COMBINED wyłącznie na lokalnym TEST (05/09/10/11/13)

  Etap 2: dobór i ewaluacja ekstraktora Re-ID (rozdział 3/6 pracy)
    reid-isolated             Izolowany benchmark ekstraktorów Re-ID (Rank-1 / mAP)
    reid-ablation             Ablacja Re-ID (Tabela 4): Hybrid/Deep × none/osnet na TEST_SEQ
    reid-e2e                  End-to-end porównanie tracker x Re-ID (HOTA / MOTA / IDF1 / IDSW)
    reid-comparison-table     Buduje czytelną tabelę porównawczą z wyników reid-e2e
    reid-summary              Generuje zbiorcze podsumowanie Etapu 1 + 2 pod pracę

  Główny system (rozdziały 4-5 pracy)
    track                     Uruchamia pełny potok śledzenia wieloobiektowego i re-identyfikacji
    eval                      Uruchamia ewaluację TrackEval dla wskazanego trackera/sekwencji

Przykłady:
    python run.py download-data
    python run.py reid-download-weights --models osnet
    python run.py track --dataset mot17 --seq MOT17-02-FRCNN
    python run.py track --dataset wildtrack
    python run.py eval --dataset mot17 --seq MOT17-02-FRCNN MOT17-04-FRCNN --tracker-name MGR_Tracker
    python run.py grid-search --smoke
    python run.py grid-search --conf-values 0.05 0.10 0.25
    python run.py select-threshold
    python run.py mot17-holdout --tracker Hybrid-SORT --model yolov8m.pt
    python run.py reid-ablation
    python run.py reid-e2e --smoke
    python run.py reid-comparison-table

Pełny, opisany krok po kroku przepływ znajduje się w README.md.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Mapowanie: nazwa komendy -> (bazowe polecenie, opis użyty przy błędnej komendzie).
# Każda komenda przyjmuje dodatkowo wszystkie argumenty podane po niej na linii poleceń
# (przekazywane bez zmian do docelowego skryptu -- np. `python run.py track --help`
# pokaże pełną pomoc main.py, nie pomoc run.py).
COMMANDS: dict[str, list[str]] = {
    "download-data": [sys.executable, str(ROOT / "data" / "download_data.py")],
    "calibrate": [sys.executable, str(ROOT / "src" / "calibration.py")],
    "test": [sys.executable, "-m", "pytest", str(ROOT / "tests")],
    "track": [sys.executable, str(ROOT / "main.py")],
    "eval": [sys.executable, str(ROOT / "run_eval.py")],
    "grid-search": [sys.executable, str(ROOT / "run_grid_experiments.py")],
    "select-threshold": [sys.executable, str(ROOT / "results-model-tracker" / "select_optimal_threshold.py")],
    "mot17-holdout": [sys.executable, str(ROOT / "run_mot17_holdout_eval.py")],
    "reid-download-weights": [sys.executable, "-m", "reid_eval.download_weights"],
    "reid-isolated": [sys.executable, "-m", "reid_eval.isolated_benchmark"],
    "reid-ablation": [sys.executable, str(ROOT / "run_reid_ablation.py")],
    "reid-e2e": [sys.executable, "-m", "reid_eval.e2e_evaluation"],
    "reid-summary": [sys.executable, "-m", "reid_eval.summarize_results"],
    "reid-comparison-table": [sys.executable, str(ROOT / "summarize_reid_results.py")],
    "reid-wildtrack-to-mot": [sys.executable, "-m", "reid_eval.wildtrack_to_mot"],
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv

    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0

    cmd, extra_args = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"Nieznana komenda: '{cmd}'\n")
        print("Dostępne komendy:", ", ".join(sorted(COMMANDS)))
        print("\nUżyj `python run.py --help` po pełny opis.")
        return 1

    full_cmd = COMMANDS[cmd] + extra_args
    result = subprocess.run(full_cmd, cwd=str(ROOT))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())