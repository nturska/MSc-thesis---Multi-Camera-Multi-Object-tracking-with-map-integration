#!/usr/bin/env python3
"""
Buduje tabelę porównawczą wyników TrackEval dla eksperymentów Re-ID
(baseline motion-only vs tracker + OSNet).

Czyta pedestrian_detailed.csv z każdego folderu wynikowego (per-sekwencja +
COMBINED) i generuje:
  - czytelną tabelę w terminalu
  - CSV: results/reid/comparison_table.csv
  - fragment LaTeX: results/reid/comparison_table.tex

Użycie (z katalogu system/):
    python summarize_reid_results.py
    python summarize_reid_results.py --results-dir results --folders \
        reid__mot17__ByteTrack__none reid__mot17__Hybrid-SORT__osnet reid__mot17__Deep_OC-SORT__osnet

WAŻNE: uruchamiaj to DOPIERO po przeewaluowaniu obu sekwencji naraz
(--seq MOT17-02-FRCNN MOT17-04-FRCNN), inaczej wiersz COMBINED w
pedestrian_detailed.csv będzie odpowiadał tylko jednej, ostatnio
ewaluowanej sekwencji.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

# Kolejność sekwencji w tabeli (COMBINED zawsze na końcu)
SEQ_ORDER = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "COMBINED"]

# Kolumny z pedestrian_detailed.csv -> (etykieta w tabeli, czy pomnożyć x100, format)
METRIC_COLUMNS = [
    ("HOTA___AUC", "HOTA", True, "{:.2f}"),
    ("DetA___AUC", "DetA", True, "{:.2f}"),
    ("AssA___AUC", "AssA", True, "{:.2f}"),
    ("MOTA", "MOTA", True, "{:.2f}"),
    ("IDF1", "IDF1", True, "{:.2f}"),
    ("IDSW", "IDSW", False, "{:.0f}"),
    ("MT", "MT", False, "{:.0f}"),
    ("PT", "PT", False, "{:.0f}"),
    ("ML", "ML", False, "{:.0f}"),
]


def parse_folder_name(folder: str) -> tuple[str, str]:
    """'reid__mot17__Hybrid-SORT__osnet' -> ('Hybrid-SORT', 'osnet')."""
    parts = folder.split("__")
    if len(parts) >= 4:
        return parts[2], parts[3]
    return folder, ""


def load_detailed_csv(path: Path) -> dict[str, dict[str, str]]:
    """Zwraca {seq_name: {kolumna: wartość}}."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["seq"]: row for row in reader if row.get("seq")}


def load_summary_txt(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        return {}
    headers = lines[0].split()
    values = lines[1].split()
    return dict(zip(headers, values))


def check_consistency(folder: str, results_dir: Path, seq_data: dict[str, dict[str, str]]) -> None:
    """
    Wykrywa dwa typowe symptomy nadpisanego/niepełnego wyniku TrackEval:
    1) brak którejkolwiek sekwencji z SEQ_ORDER[:-1] w detailed.csv,
    2) summary.txt (COMBINED) niezgodny z detailed.csv COMBINED — sygnał,
       że pliki pochodzą z różnych, niespójnych przebiegów ewaluacji.
    """
    missing = [s for s in SEQ_ORDER[:-1] if s not in seq_data]
    if missing:
        print(
            f"[UWAGA] {folder}: brak sekwencji {missing} w pedestrian_detailed.csv "
            "— najpewniej COMBINED to w rzeczywistości tylko ostatnio ewaluowana "
            "sekwencja. Przeewaluuj obiema sekwencjami naraz (--seq SEQ1 SEQ2)."
        )
        return

    summary = load_summary_txt(results_dir / folder / "pedestrian_summary.txt")
    combined = seq_data.get("COMBINED")
    if not summary or not combined:
        return
    for key_s, key_d, pct in (("HOTA", "HOTA___AUC", True), ("MOTA", "MOTA", True), ("IDF1", "IDF1", True)):
        vs = to_float(summary.get(key_s))
        vd = to_float(combined.get(key_d))
        if vs is None or vd is None:
            continue
        vd_scaled = vd * 100.0 if pct else vd
        if abs(vs - vd_scaled) > 0.05:  # tolerancja na zaokrąglenie summary.txt do 3 miejsc
            print(
                f"[UWAGA] {folder}: {key_s} w pedestrian_summary.txt ({vs}) nie zgadza się "
                f"z COMBINED w pedestrian_detailed.csv ({vd_scaled:.3f}) — pliki pochodzą "
                "z różnych przebiegów ewaluacji, wynik jest niespójny."
            )


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def build_rows(results_dir: Path, folders: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for folder in folders:
        tracker, reid = parse_folder_name(folder)
        detailed_path = results_dir / folder / "pedestrian_detailed.csv"
        seq_data = load_detailed_csv(detailed_path)
        if not seq_data:
            print(f"[UWAGA] Brak/pusty pedestrian_detailed.csv w: {detailed_path}")
            continue

        check_consistency(folder, results_dir, seq_data)
        available_seqs = [s for s in SEQ_ORDER if s in seq_data]

        for seq in available_seqs:
            row = {"Tracker": tracker, "Re-ID": reid, "Sekwencja": seq}
            src = seq_data[seq]
            for col, label, pct, fmt in METRIC_COLUMNS:
                val = to_float(src.get(col))
                if val is None:
                    row[label] = "-"
                else:
                    row[label] = fmt.format(val * 100.0 if pct else val)
            rows.append(row)
    return rows


def print_table(rows: list[dict[str, str]]) -> None:
    if not rows:
        print("Brak danych do wyświetlenia.")
        return
    headers = list(rows[0].keys())
    widths = [max(len(h), max(len(r[h]) for r in rows)) for h in headers]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(" | ".join(r[h].ljust(w) for h, w in zip(headers, widths)))


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Zapisano CSV: {path}")


def write_latex(rows: list[dict[str, str]], path: Path) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    col_spec = "|l|l|l|" + "c|" * (len(headers) - 3)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(
        r"  \caption{Porównanie metryk TrackEval: baseline motion-only (ByteTrack) "
        r"vs. tracker z re-identyfikacją (OSNet). Źródło: opracowanie własne.}"
    )
    lines.append(r"  \label{tab:reid_comparison}")
    lines.append(r"  \renewcommand{\arraystretch}{1.2}")
    lines.append(rf"  \begin{{tabular}}{{{col_spec}}}")
    lines.append(r"    \hline")
    lines.append("    " + " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\ \hline")
    for r in rows:
        lines.append("    " + " & ".join(r[h] for h in headers) + r" \\ \hline")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Zapisano LaTeX: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tabela porównawcza wyników Re-ID (TrackEval)")
    parser.add_argument("--results-dir", default="results", help="Katalog z folderami wyników")
    parser.add_argument(
        "--folders",
        nargs="+",
        default=[
            "reid__mot17__ByteTrack__none",
            "reid__mot17__Hybrid-SORT__osnet",
            "reid__mot17__Deep_OC-SORT__osnet",
        ],
        help="Nazwy folderów wynikowych do porównania",
    )
    parser.add_argument("--out-csv", default="results/reid/comparison_table.csv")
    parser.add_argument("--out-tex", default="results/reid/comparison_table.tex")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows = build_rows(results_dir, args.folders)

    print()
    print_table(rows)
    print()
    write_csv(rows, Path(args.out_csv))
    write_latex(rows, Path(args.out_tex))


if __name__ == "__main__":
    main()
