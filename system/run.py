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

  Protokół strojenie → zamrożenie → ewaluacja końcowa (configs/protocol.yaml)
    check-data                Sprawdza kompletność sekwencji obu zbiorów (strojenie / ewaluacja)
    tune                      Etap 1: siatka detektor x tracker x conf na zbiorze strojenia
    reid-ablation             Etap 2: ten sam tracker bez Re-ID i z OSNet (zbiór strojenia)
    select-config             Ranking na zbiorze strojenia + zamrożenie konfiguracji
    final-eval                Jednokrotna ewaluacja zamrożonej konfiguracji (zbiór końcowy)

  Starsze narzędzia (wyniki NIE są wynikami końcowymi)
    grid-search               Dawny grid na MOT17-02/04 (stała MIN_DETECTION_CONF)
    select-threshold          Dawna tabela "optymalny conf" z experiments_summary-*.csv
    reid-isolated             Izolowany benchmark ekstraktorów Re-ID (Rank-1 / mAP)
    reid-e2e                  Porównanie systemów tracker x Re-ID (różne trackery -- nie ablacja)
    reid-comparison-table     Tabela porównawcza z wyników reid-e2e
    reid-summary              Zbiorcze podsumowanie benchmarku Re-ID

  System wielokamerowy (WILDTRACK, configs/mtmc_protocol.yaml)
    wildtrack-calibrate       Homografie obraz -> plan terenu z oficjalnej kalibracji + błąd rzutu
    mtmc-ablation             Ablacja asocjacji globalnej: extract / tune / final-eval / all
    mtmc-diagnostics          Zdarzenia przypisań Global ID, analiza bramki po przerwie, rysunki BEV i przekazań
    mtmc-followup             Dodatkowe eksperymenty: strojenie v_max, ocena po v_max, ablacja MOG2

  Raporty do pracy
    timing-report             Czas etapów potoku (ms/klatkę ważone liczbą klatek) + sprzęt
    effective-config          Parametry faktycznie czytane przez tracker SCT + wagi i SHA-256
    verify-thesis             Zgodność liczb w tabelach tresc_pracy.tex z plikami wynikowymi

  Główny system (rozdziały 4-5 pracy)
    track                     Uruchamia pełny potok śledzenia wieloobiektowego i re-identyfikacji
    eval                      Uruchamia ewaluację TrackEval dla wskazanego trackera/sekwencji

Przykłady:
    python run.py download-data
    python run.py reid-download-weights --models osnet
    python run.py track --dataset mot17 --seq MOT17-02-FRCNN
    python run.py track --dataset wildtrack
    python run.py eval --dataset mot17 --seq MOT17-02-FRCNN MOT17-04-FRCNN --tracker-name MGR_Tracker
    python run.py check-data
    python run.py tune --smoke
    python run.py tune
    python run.py reid-ablation
    python run.py select-config
    python run.py final-eval --reid-ablation
    python run.py wildtrack-calibrate
    python run.py mtmc-ablation all
    python run.py mtmc-diagnostics
    python run.py verify-thesis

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
    "check-data": [sys.executable, "-m", "src.protocol"],
    "tune": [sys.executable, str(ROOT / "run_tuning.py")],
    "reid-ablation": [sys.executable, str(ROOT / "run_reid_ablation.py")],
    "select-config": [sys.executable, str(ROOT / "select_config.py")],
    "final-eval": [sys.executable, str(ROOT / "run_final_eval.py")],
    "grid-search": [sys.executable, str(ROOT / "run_grid_experiments.py")],
    "select-threshold": [sys.executable, str(ROOT / "results-model-tracker" / "process_results.py")],
    "reid-download-weights": [sys.executable, "-m", "reid_eval.download_weights"],
    "reid-isolated": [sys.executable, "-m", "reid_eval.isolated_benchmark"],
    "reid-e2e": [sys.executable, "-m", "reid_eval.e2e_evaluation"],
    "reid-summary": [sys.executable, "-m", "reid_eval.summarize_results"],
    "reid-comparison-table": [sys.executable, str(ROOT / "summarize_reid_results.py")],
    "reid-wildtrack-to-mot": [sys.executable, "-m", "reid_eval.wildtrack_to_mot"],
    "wildtrack-calibrate": [sys.executable, "-m", "src.wildtrack_geometry"],
    "mtmc-ablation": [sys.executable, str(ROOT / "run_mtmc_ablation.py")],
    "mtmc-diagnostics": [sys.executable, str(ROOT / "run_mtmc_diagnostics.py")],
    "mtmc-followup": [sys.executable, str(ROOT / "run_mtmc_followup.py")],
    "timing-report": [sys.executable, str(ROOT / "report_timing.py")],
    "effective-config": [sys.executable, str(ROOT / "report_effective_config.py")],
    "verify-thesis": [sys.executable, str(ROOT / "verify_thesis_numbers.py")],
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