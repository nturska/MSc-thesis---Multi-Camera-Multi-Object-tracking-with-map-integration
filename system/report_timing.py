#!/usr/bin/env python3
"""
Raport czasu przetwarzania z plików `results/<przebieg>/timing/*.json` (zapisywanych przez main.py).

Dla każdego przebiegu podaje średni czas etapów na klatkę jednej kamery, ważony liczbą klatek
(tak jak kolumna „Czas” w tabelach pracy), oraz wynikające z niego FPS:
    det     detekcja (Ultralytics predict, z kopiowaniem wyników na CPU),
    motion  walidacja względem maski MOG2 (CPU, pełna rozdzielczość klatki),
    sct     aktualizacja trackera SCT (z ekstrakcją cech OSNet wewnątrz trackera),
    reid    rzut na plan i druga ekstrakcja OSNet dla asocjacji globalnej (tylko tryb wielokamerowy),
    read    odczyt i dekodowanie klatki (tylko przebiegi z nowszym main.py; poza czasem przetwarzania).
Ładowanie modeli nie jest mierzone. Asocjacja globalna jest raportowana osobno (assoc_ms_per_frame).

Użycie:
    python run.py timing-report                           # przebiegi opisane w pracy
    python run.py timing-report --runs final__yolov8m__TrackTrack__conf0.05__reid-osnet__f97a8d49
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SYSTEM_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SYSTEM_DIR / "results"
OUT_DIR = RESULTS_DIR / "timing_report"

DEFAULT_RUNS = [
    "tune__yolov8m__TrackTrack__conf0.05__reid-osnet__f97a8d49",
    "tune__yolov8m__TrackTrack__conf0.05__reid-none__cee63960",
    "final__yolov8m__TrackTrack__conf0.05__reid-osnet__f97a8d49",
    "final__yolov8m__TrackTrack__conf0.05__reid-none__cee63960",
    "mtmc/extract_final_eval",
]
STAGES = ("det", "motion", "sct", "reid")


def load_run(run_dir: Path) -> list[dict[str, Any]]:
    files = sorted((run_dir / "timing").glob("*.json"))
    return [{"name": p.stem, **json.loads(p.read_text(encoding="utf-8"))} for p in files]


def summarize(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Średnie ms/klatkę ważone liczbą klatek (suma czasów / suma klatek)."""
    frames = sum(int(e["frames"]) for e in entries)
    if frames == 0:
        return {"frames": 0}
    out: dict[str, Any] = {"frames": frames, "n_files": len(entries)}
    for stage in STAGES:
        out[f"{stage}_ms"] = round(1000.0 * sum(float(e.get(f"{stage}_s", 0.0)) for e in entries) / frames, 2)
    out["proc_ms"] = round(sum(out[f"{s}_ms"] for s in STAGES), 2)
    out["proc_fps"] = round(1000.0 / out["proc_ms"], 2) if out["proc_ms"] > 0 else None
    if all("read_s" in e for e in entries):
        out["read_ms"] = round(1000.0 * sum(float(e["read_s"]) for e in entries) / frames, 2)
        out["fps_with_read"] = round(1000.0 / (out["proc_ms"] + out["read_ms"]), 2)
    hardware = [e["hardware"] for e in entries if "hardware" in e]
    out["hardware"] = hardware[0] if hardware else "brak (przebieg sprzed zapisu sprzętu)"
    return out


def resolve_run(name: str) -> Path | None:
    exact = RESULTS_DIR / name
    if (exact / "timing").is_dir():
        return exact
    matches = sorted(p.parent for p in RESULTS_DIR.glob(f"{name}*/timing"))
    return matches[0] if matches else None


def _fmt(v: Any) -> str:
    return "--" if v is None else f"{float(v):.1f}".replace(".", ",")


def table_tex(rows: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Średni czas etapów potoku na klatkę jednej kamery [ms], ważony liczbą klatek, bez ładowania"
        r" modeli i~odczytu klatki. SCT obejmuje ekstrakcję cech wewnątrz trackera; Re-ID/BEV -- drugą ekstrakcję"
        r" cech i~rzut na plan dla asocjacji globalnej. Źródło: opracowanie własne.}",
        r"  \label{tab:czas_etapow}",
        r"  \begin{tabular}{lrrrrrr}",
        r"    \toprule",
        r"    Przebieg & Detekcja & MOG2 & SCT & Re-ID/BEV & Razem & FPS \\",
        r"    \midrule",
    ]
    for label, s in rows:
        label_tex = label.replace("_", r"\_")
        lines.append(
            f"    {label_tex} & {_fmt(s['det_ms'])} & {_fmt(s['motion_ms'])} & {_fmt(s['sct_ms'])} & "
            f"{_fmt(s['reid_ms'])} & {_fmt(s['proc_ms'])} & {_fmt(s['proc_fps'])} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Raport czasu etapów potoku z plików timing/*.json")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS,
                        help="Katalogi w results/ (dopuszczalny prefiks nazwy, np. bez skrótu konfiguracji)")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {}
    rows: list[tuple[str, dict[str, Any]]] = []
    for name in args.runs:
        run_dir = resolve_run(name)
        if run_dir is None:
            print(f"[POMINIĘTO] brak results/{name}*/timing")
            continue
        entries = load_run(run_dir)
        label = str(run_dir.relative_to(RESULTS_DIR))
        summary = summarize(entries)
        summary["per_file"] = {e["name"]: summarize([e]) for e in entries}
        for v in summary["per_file"].values():
            v.pop("hardware", None)
        report[label] = summary
        rows.append((label, summary))
        print(f"\n{label}  ({summary['frames']} klatek, {summary['n_files']} plików)")
        print("  " + "  ".join(f"{s}={summary[f'{s}_ms']:.1f}" for s in STAGES)
              + f"  razem={summary['proc_ms']:.1f} ms  FPS={summary['proc_fps']}")
        if "read_ms" in summary:
            print(f"  odczyt klatki={summary['read_ms']:.1f} ms  FPS z odczytem={summary['fps_with_read']}")
        print(f"  sprzęt: {summary['hardware']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "timing_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "timing_table.tex").write_text(table_tex(rows), encoding="utf-8")
    print(f"\n✓ {OUT_DIR / 'timing_report.json'}\n✓ {OUT_DIR / 'timing_table.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
