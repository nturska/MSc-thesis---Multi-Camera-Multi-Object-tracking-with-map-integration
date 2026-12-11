#!/usr/bin/env python3
"""Wykresy do pracy z już zapisanych wyników (bez ponownej ewaluacji).

Zapis: rysunki/*.png (katalog grafik pracy).

    python plot_thesis_figures.py
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl-"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYSTEM_DIR = Path(__file__).resolve().parent
ROOT = SYSTEM_DIR.parent
OUT = ROOT / "rysunki"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})

C_IDF1 = "#4C78A8"
C_HOTA = "#F58518"
C_HAND = "#54A24B"
C_BEV = "#E45756"
C_REID = "#4C78A8"
C_DET = "#4C78A8"
C_MOG = "#F58518"
C_SCT = "#54A24B"
C_REID_T = "#E45756"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pl(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def plot_variants(path: Path) -> None:
    rows = {r["mode"]: r for r in _read(SYSTEM_DIR / "results/mtmc/final/results.csv")}
    order = ["none", "reid", "bev", "reid_bev"]
    labels = ["Bez asocjacji", "Re-ID\n(brak BEV)", "BEV\n(brak Re-ID)", "Re-ID + BEV"]
    series = [
        ("IDF1", "MTMC_IDF1", C_IDF1),
        ("HOTA", "MTMC_HOTA", C_HOTA),
        ("Przejścia", "handover_acc", C_HAND),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    import numpy as np

    x = np.arange(len(order))
    width = 0.24
    for i, (name, key, color) in enumerate(series):
        vals = [float(rows[m][key]) for m in order]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, _pl(val),
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Wartość [%]")
    ax.set_ylim(0, 55)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, lw=0.4, color="#dddddd")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_vmax(path: Path) -> None:
    grid = _read(SYSTEM_DIR / "results/mtmc/followup/vmax/vmax_grid.csv")
    final = _read(SYSTEM_DIR / "results/mtmc/followup/vmax/final_vmax.csv")
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    style = {
        "bev": ("BEV (brak Re-ID w asocjacji), klatki 1–200", C_BEV, "o"),
        "reid_bev": ("Re-ID + BEV, klatki 1–200", C_REID, "o"),
    }
    for mode, (label, color, marker) in style.items():
        pts = sorted((float(r["max_speed"]), float(r["MTMC_IDF1"])) for r in grid if r["mode"] == mode)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker=marker, lw=1.6, label=label)
    final_style = {
        "bev": ("BEV, klatki 201–400", C_BEV, "s"),
        "reid_bev": ("Re-ID + BEV, klatki 201–400", C_REID, "s"),
    }
    for mode, (label, color, marker) in final_style.items():
        row = next(r for r in final if r["mode"] == mode)
        ax.scatter([float(row["max_speed"])], [float(row["MTMC_IDF1"])], s=46, color=color,
                   marker=marker, zorder=4, label=label)
    ax.set_xlabel(r"$v_{\mathrm{max}}$ [cm/s]")
    ax.set_ylabel("IDF1 [%]")
    ax.set_xticks([0, 50, 100, 140, 200])
    ax.set_ylim(18, 50)
    ax.annotate("ocena końcowa", (18, 44.6), fontsize=8, color="#333333")
    ax.legend(frameon=False, loc="center right")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, lw=0.4, color="#dddddd")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_reid(path: Path) -> None:
    tuning = [r for r in _read(SYSTEM_DIR / "results/tuning/reid_ablation.csv") if r["seq"] == "MEAN"]
    final = next(r for r in _read(SYSTEM_DIR / "results/final/f97a8d493175/reid_ablation.csv")
                 if r["seq"] == "MEAN" and r["tracker"] == "TrackTrack")
    labels = [r["tracker"].replace("_", " ") for r in tuning] + ["TrackTrack\n(ocena)"]
    hota = [float(r["delta_HOTA"]) for r in tuning] + [float(final["delta_HOTA"])]
    idf1 = [float(r["delta_IDF1"]) for r in tuning] + [float(final["delta_IDF1"])]
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(labels))
    width = 0.36
    b1 = ax.bar(x - width / 2, hota, width, label="Δ HOTA", color=C_HOTA)
    b2 = ax.bar(x + width / 2, idf1, width, label="Δ IDF1", color=C_IDF1)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + (0.06 if val >= 0 else -0.14),
                    _pl(val), ha="center", va="bottom" if val >= 0 else "top", fontsize=7)
    ax.axhline(0, color="#444444", lw=0.6)
    ax.set_xticks(x, labels)
    ax.set_ylim(-0.85, 2.7)
    ax.set_ylabel("Różnica [p.p.], OSNet względem braku Re-ID")
    ax.legend(frameon=False, ncol=2)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, lw=0.4, color="#dddddd")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_timing(path: Path) -> None:
    rows = {r["variant"]: r for r in _read(SYSTEM_DIR / "results/mtmc/followup/mog2/mog2_ablation.csv")}
    stages = [("det_ms", "Detekcja", C_DET), ("mog2_ms", "MOG2", C_MOG),
              ("sct_ms", "SCT + OSNet", C_SCT), ("reid_ms", "Ekstrakcja Re-ID", C_REID_T)]
    order = ["z MOG2", "bez MOG2"]
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for key, label, color in stages:
        vals = np.array([float(rows[name][key]) for name in order])
        ax.bar(x, vals, 0.55, bottom=bottom, label=label, color=color)
        for i, val in enumerate(vals):
            if val >= 8:
                ax.text(x[i], bottom[i] + val / 2, _pl(val, 0), ha="center", va="center",
                        color="white", fontsize=8)
        bottom += vals
    for i, name in enumerate(order):
        ax.text(x[i], bottom[i] + 4, _pl(float(rows[name]["total_ms"]), 0) + " ms",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, order)
    ax.set_ylabel("Czas klatki jednej kamery [ms]")
    ax.set_ylim(0, 280)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, lw=0.4, color="#dddddd")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_variants(OUT / "wykres_warianty_asocjacji.png")
    plot_vmax(OUT / "wykres_vmax_idf1.png")
    plot_reid(OUT / "wykres_reid_trackery.png")
    plot_timing(OUT / "wykres_czas_etapow.png")
    print("zapisano wykresy w", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
