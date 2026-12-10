#!/usr/bin/env python3
"""
Porównuje liczby w tabelach `tresc_pracy.tex` z plikami wynikowymi.

Agregacja (taka, jaką deklarują podpisy tabel):
    HOTA, DetA, AssA, MOTA, IDF1   średnia arytmetyczna wartości z sekwencji,
    IDSW                           suma z sekwencji,
    Czas [ms]                      suma czasu przetwarzania / suma klatek (średnia ważona liczbą klatek),
    FPS                            1000 / Czas.
Próg dla każdej pary detektor–tracker i ranking: średnia HOTA, remis — IDF1, potem niższy próg.

Sprawdzane tabele (etykiety LaTeX):
    tab:strojenie_detektor_tracker, tab:wybrane_kombinacje_mot17,
    tab:reid_ablacja_strojenie, tab:reid_ablacja_koncowa, tab:wyniki_koncowe, tab:mtmc_skladowe.

Użycie:
    python run.py verify-thesis [--tex ../tresc_pracy.tex]
Kod wyjścia 1, gdy którakolwiek wartość się nie zgadza.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

SYSTEM_DIR = Path(__file__).resolve().parent
RESULTS = SYSTEM_DIR / "results"
DEFAULT_TEX = SYSTEM_DIR.parent / "tresc_pracy.tex"
PCT = ("HOTA", "DetA", "AssA", "MOTA", "IDF1")
MTMC_LABELS = {
    "Bez asocjacji globalnej": "none",
    "Re-ID bez BEV": "reid",
    "BEV bez Re-ID": "bev",
    "Re-ID (brak BEV w asocjacji)": "reid",
    "BEV (brak Re-ID w asocjacji)": "bev",
    "Re-ID + BEV w asocjacji": "reid_bev",
    "Re-ID + BEV": "reid_bev",
}

Row = list[str]


# ---------------------------------------------------------------------------
# odczyt tabel z LaTeX
# ---------------------------------------------------------------------------

def _strip_cell(cell: str) -> str:
    cell = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", cell)
    cell = re.sub(r"\\(?:textbf|textit|emph|texttt)\{([^}]*)\}", r"\1", cell)
    return cell.replace("\\_", "_").replace("$\\Delta$", "Delta").replace("$", "").strip()


def table_rows(tex: str, label: str) -> list[Row]:
    m = re.search(r"\\label\{" + re.escape(label) + r"\}(.*?)\\end\{tabular\}", tex, re.S)
    if m is None:
        return []
    body = m.group(1).split("\\midrule", 1)[-1]
    rows = []
    for line in body.split("\\\\"):
        line = re.sub(r"\\(?:midrule|bottomrule|toprule|hline)", "", line).strip()
        if "&" in line:
            rows.append([_strip_cell(c) for c in line.split("&")])
    return rows


def num(cell: str) -> float | None:
    cell = cell.replace(",", ".").replace("+", "").strip()
    try:
        return float(cell)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# wartości źródłowe
# ---------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate(per_seq: list[dict[str, str]]) -> dict[str, float]:
    n = len(per_seq)
    out = {m: sum(float(r[m]) for r in per_seq) / n for m in PCT}
    out["IDSW"] = sum(int(float(r["IDSW"])) for r in per_seq)
    frames = [int(r["n_frames"]) for r in per_seq if r.get("n_frames")]
    fps = [float(r["proc_fps"]) for r in per_seq if r.get("proc_fps")]
    if frames and len(frames) == len(fps) == n:
        ms = 1000.0 * sum(f / p for f, p in zip(frames, fps)) / sum(frames)
        out["Czas"] = ms
        out["FPS"] = 1000.0 / ms
    return out


def grid_runs() -> list[dict[str, Any]]:
    rows = [r for r in read_csv(RESULTS / "tuning" / "per_sequence.csv")
            if r["stage"] == "grid" and r["status"] == "ok" and r["seq"] != "COMBINED"]
    by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_run[r["run_folder"]].append(r)
    runs = []
    for folder, seqs in by_run.items():
        r0 = seqs[0]
        runs.append({
            "model": r0["model"].removesuffix(".pt"), "tracker": r0["tracker"],
            "conf": float(r0["conf"]), "reid": r0["reid"], "n_seq": len(seqs), **aggregate(seqs),
        })
    return runs


def _rank_key(run: dict[str, Any]) -> tuple:
    return (round(run["HOTA"], 4), round(run["IDF1"], 4), -run["conf"])


def ablation_pairs(path: Path) -> dict[tuple[str, str, float], dict[str, dict[str, float]]]:
    groups: dict[tuple[str, str, float], list[dict[str, str]]] = defaultdict(list)
    for r in read_csv(path):
        if r["seq"] in ("COMBINED", "MEAN"):
            continue
        groups[(r["model"].removesuffix(".pt"), r["tracker"], float(r["conf"]))].append(r)
    out = {}
    for key, rows in groups.items():
        variants = {}
        for variant in ("none", "osnet"):
            vals = {m: sum(float(r[f"{m}_{variant}"]) for r in rows) / len(rows) for m in PCT}
            vals["IDSW"] = sum(int(float(r[f"IDSW_{variant}"])) for r in rows)
            variants[variant] = vals
        variants["Delta"] = {m: variants["osnet"][m] - variants["none"][m] for m in (*PCT, "IDSW")}
        out[key] = variants
    return out


def frozen_dir() -> Path:
    doc = yaml.safe_load((SYSTEM_DIR / "configs" / "frozen" / "frozen_config.yaml").read_text(encoding="utf-8"))
    return RESULTS / "final" / doc["frozen_id"]


# ---------------------------------------------------------------------------
# porównania
# ---------------------------------------------------------------------------

class Checker:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checked = 0

    def value(self, where: str, column: str, shown: str, expected: float, digits: int = 2) -> None:
        got = num(shown)
        self.checked += 1
        tol = 0.5 * 10 ** (-digits) + 1e-6
        if got is None or abs(got - expected) > tol:
            self.errors.append(f"{where} | {column}: w pracy {shown!r}, z wyników {expected:.{digits}f}")

    def missing(self, where: str) -> None:
        self.errors.append(f"{where}: brak tabeli lub wiersza w pracy")


def check_tuning_table(tex: str, ck: Checker, runs: list[dict[str, Any]]) -> None:
    label = "tab:strojenie_detektor_tracker"
    rows = table_rows(tex, label)
    if not rows:
        return ck.missing(label)
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        key = (run["model"], run["tracker"])
        if key not in best or _rank_key(run) > _rank_key(best[key]):
            best[key] = run
    detector = ""
    cols = ["HOTA", "MOTA", "IDF1", "IDSW", "AssA", "DetA", "Czas", "FPS"]
    for row in rows:
        detector = row[0] or detector
        key = (detector, row[1])
        where = f"{label} {detector} {row[1]}"
        if key not in best:
            ck.missing(where)
            continue
        run = best[key]
        ck.value(where, "Conf", row[3], run["conf"])
        for col, cell in zip(cols, row[4:]):
            if col in run:
                ck.value(where, col, cell, run[col], 0 if col == "IDSW" else 1 if col in ("Czas", "FPS") else 2)


def check_top_table(tex: str, ck: Checker, runs: list[dict[str, Any]]) -> None:
    label = "tab:wybrane_kombinacje_mot17"
    rows = table_rows(tex, label)
    if not rows:
        return ck.missing(label)
    ranked = sorted(
        (r for r in runs if not (r["tracker"] == "Hybrid-SORT" and r["conf"] == 0.10)),
        key=_rank_key, reverse=True,
    )
    for i, (row, run) in enumerate(zip(rows, ranked), start=1):
        where = f"{label} miejsce {i}"
        if row[0].lower().replace("yolo", "yolov").replace("yolovv", "yolov") != run["model"] or row[1] != run["tracker"]:
            ck.errors.append(f"{where}: w pracy {row[0]} {row[1]}, z wyników {run['model']} {run['tracker']}")
            continue
        ck.value(where, "Conf", row[2], run["conf"])
        for col, cell in zip(["HOTA", "MOTA", "IDF1", "IDSW", "FPS"], row[3:]):
            ck.value(where, col, cell, run[col], 0 if col == "IDSW" else 1 if col == "FPS" else 2)


def check_ablation(tex: str, ck: Checker, label: str, path: Path) -> None:
    rows = table_rows(tex, label)
    if not rows:
        return ck.missing(label)
    pairs = ablation_pairs(path)
    current: tuple[str, str, float] | None = None
    cols = ["HOTA", "AssA", "DetA", "MOTA", "IDF1", "IDSW"]
    for row in rows:
        if row[0]:
            current = (row[1], row[0], float(row[2]))
        variant = row[3]
        where = f"{label} {current} {variant}"
        if current not in pairs or variant not in pairs[current]:
            ck.missing(where)
            continue
        vals = pairs[current][variant]
        for col, cell in zip(cols, row[4:]):
            ck.value(where, col, cell, vals[col], 0 if col == "IDSW" else 2)


def check_final_table(tex: str, ck: Checker) -> None:
    label = "tab:wyniki_koncowe"
    rows = table_rows(tex, label)
    if not rows:
        return ck.missing(label)
    src = {r["seq"]: r for r in read_csv(frozen_dir() / "per_sequence.csv") if r["stage"] == "final"}
    for row in rows:
        where = f"{label} {row[0]}"
        if row[0] not in src:
            ck.missing(where)
            continue
        for col, cell in zip(["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"], row[1:]):
            ck.value(where, col, cell, float(src[row[0]][col]), 0 if col == "IDSW" else 2)


def _trackeval_summary(path: Path) -> dict[str, float]:
    header, values = path.read_text(encoding="utf-8").splitlines()[:2]
    return dict(zip(header.split(), map(float, values.split())))


def check_mtmc_components(tex: str, ck: Checker) -> None:
    label = "tab:mtmc_skladowe"
    rows = table_rows(tex, label)
    if not rows:
        return ck.missing(label)
    for row in rows:
        mode = MTMC_LABELS.get(row[0])
        summary = RESULTS / "mtmc" / "final" / str(mode) / "mtmc" / "trackers" / "eval" / "pedestrian_summary.txt"
        where = f"{label} {row[0]}"
        if mode is None or not summary.is_file():
            ck.missing(where)
            continue
        s = _trackeval_summary(summary)
        for col, cell in zip(["AssRe", "AssPr", "AssA", "IDs"], row[1:]):
            ck.value(where, col, cell, s[col], 0 if col == "IDs" else 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zgodność tabel pracy z plikami wynikowymi")
    parser.add_argument("--tex", default=str(DEFAULT_TEX))
    args = parser.parse_args(argv)
    tex = Path(args.tex).read_text(encoding="utf-8")

    ck = Checker()
    runs = grid_runs()
    check_tuning_table(tex, ck, runs)
    check_top_table(tex, ck, runs)
    check_ablation(tex, ck, "tab:reid_ablacja_strojenie", RESULTS / "tuning" / "reid_ablation.csv")
    check_ablation(tex, ck, "tab:reid_ablacja_koncowa", frozen_dir() / "reid_ablation.csv")
    check_final_table(tex, ck)
    check_mtmc_components(tex, ck)

    print(f"Sprawdzono {ck.checked} wartości.")
    if ck.errors:
        print(f"Niezgodności ({len(ck.errors)}):")
        for e in ck.errors:
            print("  " + e)
        return 1
    print("Wszystkie wartości zgodne z wynikami.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
