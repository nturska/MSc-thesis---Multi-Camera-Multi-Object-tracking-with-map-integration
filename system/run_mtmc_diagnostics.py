#!/usr/bin/env python3
"""
Diagnostyka asocjacji globalnej na zapisanym strumieniu WILDTRACK (bez ponownej detekcji).

Odtwarza strumienie z `results/mtmc/cache/<zakres>/observations.pkl` z progami wybranymi
w `results/mtmc/tuning/selected.yaml` i zapisuje w `results/mtmc/diagnostics/`:
    events_<zakres>_<wariant>.csv   każda decyzja o trackletcie (dopasowanie / nowe Global ID),
                                    z przerwą Δt, odległością na planie i szerokością bramki,
    gate_summary.yaml / .tex        dopasowania równoczesne vs po przerwie, rozkład Δt i bramki,
    gate_sensitivity.csv            bramka stała (v_max = 0) vs rosnąca — TYLKO zakres strojenia,
                                    analiza dodatkowa po zamrożeniu progów (nie zmienia wyboru),
    bev_trajectories.png            trajektorie na planie w kolorach Global ID (Re-ID + BEV),
    handover_frame<N>.png           przykładowa klatka: ta sama osoba w kilku kamerach.

Użycie:
    python run.py mtmc-diagnostics
    python run.py mtmc-diagnostics --no-sensitivity --no-figures
    python run.py mtmc-diagnostics --tables-only     # tylko .tex z zapisanych wyników
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SYSTEM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SYSTEM_DIR))

from run_mtmc_ablation import OUT_DIR, load_protocol, load_stream, score  # noqa: E402
from src.mtmc_association import associate_stream  # noqa: E402

DIAG_DIR = OUT_DIR / "diagnostics"
MODES = ("reid", "bev", "reid_bev")
GAP_BINS_S = (0.0, 1.0, 2.5, 5.0, 10.0)
EVENT_FIELDS = [
    "frame_idx", "camera_id", "local_track_id", "tracklet_frames", "matched", "global_id", "cost",
    "simultaneous", "gap_s", "dist_cm", "gate_cm", "cameras_seen",
]


def selected_params(protocol: dict[str, Any], smoke: bool) -> dict[str, dict[str, Any]]:
    path = OUT_DIR / ("smoke" if smoke else "") / "tuning" / "selected.yaml"
    if not path.is_file():
        raise SystemExit(f"[ERROR] Brak {path}. Najpierw: python run.py mtmc-ablation tune")
    selected = yaml.safe_load(path.read_text(encoding="utf-8"))
    if selected["provenance"]["protocol_sha256"] != protocol["_sha256"]:
        raise SystemExit("[ERROR] Protokół MTMC zmienił się po strojeniu.")
    return {mode: selected["modes"][mode]["params"] for mode in selected["modes"]}


def replay(protocol, stream, mode: str, params: dict[str, Any]) -> tuple[list, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    rows = associate_stream(stream["frames"], mode, {**protocol["association_fixed"], **params},
                            roi=protocol["roi"], events=events)
    return rows, events


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "median": None, "p90": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {"n": int(arr.size), "median": round(float(np.median(arr)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1), "max": round(float(arr.max()), 1)}


def gate_summary(events: list[dict[str, Any]], roi: dict[str, float]) -> dict[str, Any]:
    matched = [e for e in events if e["matched"]]
    simultaneous = [e for e in matched if e["simultaneous"]]
    after_gap = [e for e in matched if not e["simultaneous"]]
    roi_diag = math.hypot(roi["x_max"] - roi["x_min"], roi["y_max"] - roi["y_min"])
    bins = {"0 s": sum(1 for e in after_gap if e["gap_s"] == 0)}
    edges = [*GAP_BINS_S, math.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        bins[f"({lo:g}, {hi:g}] s"] = sum(1 for e in after_gap if lo < e["gap_s"] <= hi)
    return {
        "decisions": len(events),
        "new_ids": len(events) - len(matched),
        "matched": len(matched),
        "matched_simultaneous": len(simultaneous),
        "matched_after_gap": len(after_gap),
        "share_simultaneous_pct": round(100.0 * len(simultaneous) / len(matched), 1) if matched else None,
        "gap_s_after_gap": _quantiles([e["gap_s"] for e in after_gap]),
        "gap_bins_after_gap": bins,
        "gate_cm_after_gap": _quantiles([e["gate_cm"] for e in after_gap]),
        "dist_cm_simultaneous": _quantiles([e["dist_cm"] for e in simultaneous]),
        "dist_cm_after_gap": _quantiles([e["dist_cm"] for e in after_gap]),
        "gate_over_roi_diagonal_pct_median": (
            round(100.0 * float(np.median([e["gate_cm"] for e in after_gap])) / roi_diag, 1) if after_gap else None
        ),
    }


def write_events(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for e in events:
            writer.writerow({**e, "cameras_seen": json.dumps(e.get("cameras_seen", []))})


def _fmt(v: Any, digits: int = 1) -> str:
    return "--" if v is None else (str(v) if isinstance(v, int) else f"{float(v):.{digits}f}".replace(".", ","))


def _med_p90(q: dict[str, Any], digits: int) -> str:
    return f"{_fmt(q['median'], digits)} ({_fmt(q['p90'], digits)})"


def summary_tex(summary: dict[str, dict[str, Any]], labels: dict[str, str]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Dopasowania trackletów do istniejących Global ID na zakresie ewaluacji końcowej WILDTRACK"
        r" (klatki 201--400, progi z~tabeli~\ref{tab:mtmc_strojenie}). Równoczesne -- tożsamość była widoczna"
        r" w~innej kamerze w~czasie trwania trackletu. Po przerwie -- tożsamość nie była w~tym czasie widoczna"
        r" w~żadnej kamerze. $d$ -- odległość na planie między trackletem a~ostatnim położeniem tożsamości,"
        r" $\Delta t$ -- przerwa, bramka -- $d_{BEV,\max} + v_{\max}\Delta t$ (wariant Re-ID bez BEV nie używa"
        r" bramki). Wartości: mediana (90.~percentyl). Źródło: opracowanie własne.}",
        r"  \label{tab:mtmc_bramka}",
        r"  \small",
        r"  \begin{tabular}{lrrrrrrr}",
        r"    \toprule",
        r"            & \multicolumn{3}{c}{Równoczesne} & \multicolumn{4}{c}{Po przerwie} \\",
        r"    \cmidrule(lr){2-4} \cmidrule(lr){5-8}",
        r"    Wariant & Liczba & [\%] & $d$ [cm] & Liczba & $\Delta t$ [s] & $d$ [cm] & Bramka [cm] \\",
        r"    \midrule",
    ]
    for mode, s in summary.items():
        gate = "--" if mode == "reid" else _med_p90(s["gate_cm_after_gap"], 0)
        lines.append(
            f"    {labels[mode]} & {s['matched_simultaneous']} & {_fmt(s['share_simultaneous_pct'])} & "
            f"{_med_p90(s['dist_cm_simultaneous'], 0)} & {s['matched_after_gap']} & "
            f"{_med_p90(s['gap_s_after_gap'], 1)} & {_med_p90(s['dist_cm_after_gap'], 0)} & {gate} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def sensitivity_tex(rows: list[dict[str, Any]], labels: dict[str, str]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Wrażliwość asocjacji na składnik $v_{\max}\Delta t$ bramki przestrzennej: zakres strojenia"
        r" WILDTRACK (klatki 1--200), progi $d_{BEV,\max}$ i~$d_{wyg,\max}$ wybrane w~strojeniu. Analiza wykonana"
        r" po zamrożeniu progów; nie zmienia konfiguracji ocenionej na zakresie 201--400. IDF1, HOTA i~AssA --"
        r" metryki wielokamerowe [\%], przejścia -- poprawność przejść między kamerami [\%] (199 osób)."
        r" Źródło: opracowanie własne.}",
        r"  \label{tab:mtmc_vmax}",
        r"  \begin{tabular}{lrrrrrr}",
        r"    \toprule",
        r"    Wariant & $v_{\max}$ [cm/s] & IDF1 & HOTA & AssA & Liczba Global ID & Przejścia \\",
        r"    \midrule",
    ]
    for r in rows:
        lines.append(
            f"    {labels[r['mode']]} & {float(r['max_speed']):.0f} & {_fmt(r['MTMC_IDF1'], 2)} & "
            f"{_fmt(r['MTMC_HOTA'], 2)} & {_fmt(r['MTMC_AssA'], 2)} & {int(float(r['MTMC_IDs']))} & "
            f"{_fmt(r['handover_acc'], 1)} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def write_tables(labels: dict[str, str]) -> None:
    doc = yaml.safe_load((DIAG_DIR / "gate_summary.yaml").read_text(encoding="utf-8"))
    (DIAG_DIR / "gate_summary.tex").write_text(summary_tex(doc["summary"]["final_eval"], labels), encoding="utf-8")
    sens_csv = DIAG_DIR / "gate_sensitivity.csv"
    if sens_csv.is_file():
        with open(sens_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        (DIAG_DIR / "gate_sensitivity.tex").write_text(sensitivity_tex(rows, labels), encoding="utf-8")


def run_sensitivity(protocol, params_by_mode: dict[str, dict[str, Any]], smoke: bool) -> list[dict[str, Any]]:
    """Bramka stała (v_max = 0) wobec rosnącej, przy progach wybranych w strojeniu — tylko zakres strojenia."""
    stream, manifest = load_stream("tuning", smoke)
    out = []
    for mode in ("bev", "reid_bev"):
        for v_max in (0.0, float(protocol["association_fixed"]["max_speed"])):
            params = {**params_by_mode[mode], "max_speed": v_max}
            metrics = score(protocol, stream, manifest, mode, params, DIAG_DIR / "work" / f"{mode}_vmax{v_max:g}")
            out.append({"mode": mode, "max_speed": v_max, **{k: metrics[k] for k in (
                "MTMC_IDF1", "MTMC_HOTA", "MTMC_AssA", "MTMC_IDs", "SCT_IDF1", "handover_acc", "ids_per_person")}})
            logging.info("  %-8s v_max=%-5g MTMC IDF1=%s", mode, v_max, metrics["MTMC_IDF1"])
    return out


def _gid_color(gid: int):
    import matplotlib.pyplot as plt

    return plt.get_cmap("tab20")(gid % 20)


def bev_figure(stream, rows, protocol, path: Path, max_ids: int = 12) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bev = {(o["camera_id"], f["frame_idx"], tuple(o["box"])): o["bev"] for f in stream["frames"] for o in f["observations"]}
    by_gid: dict[int, list[tuple[int, int, float, float]]] = {}
    for cam, frame, gid, box in rows:
        if gid is not None and (cam, frame, tuple(box)) in bev:
            x, y = bev[(cam, frame, tuple(box))]
            by_gid.setdefault(gid, []).append((frame, cam, x, y))
    ranked = sorted(by_gid, key=lambda g: (-len({c for _, c, _, _ in by_gid[g]}), -len(by_gid[g])))[:max_ids]
    roi = protocol["roi"]
    fig, ax = plt.subplots(figsize=(5, 12))
    ax.add_patch(plt.Rectangle((roi["x_min"], roi["y_min"]), roi["x_max"] - roi["x_min"], roi["y_max"] - roi["y_min"],
                               fill=False, ls="--", lw=0.8, color="gray"))
    markers = "ovs^Dp*"
    for gid in ranked:
        pts = sorted(by_gid[gid])
        color = _gid_color(gid)
        for cam in sorted({c for _, c, _, _ in pts}):
            sel = [(x, y) for _, c, x, y in pts if c == cam]
            ax.scatter(*zip(*sel), s=8, color=color, marker=markers[(cam - 1) % len(markers)], alpha=0.8)
        ax.annotate(str(gid), pts[0][2:], fontsize=7, color=color)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_aspect("equal")
    ax.set_title("Global ID na planie terenu (Re-ID + BEV)\nkształt znacznika = kamera", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def handover_figure(stream, rows, events, protocol, out_dir: Path) -> Path | None:
    """Klatka, w której tracklet dołączył do Global ID widocznego równocześnie w innych kamerach."""
    import cv2

    candidates = [e for e in events if e["matched"] and e["simultaneous"] and len(e["cameras_seen"]) >= 2]
    if not candidates:
        return None
    event = max(candidates, key=lambda e: (len(e["cameras_seen"]), -e["frame_idx"]))
    frame, gid = event["frame_idx"], event["global_id"]
    names = {c["id"]: c["name"] for c in stream["cameras"]}
    cams = sorted({cam for cam, f, g, _ in rows if f == frame and g == gid})
    tiles = []
    for cam in cams:
        img_path = SYSTEM_DIR / protocol["data_root"] / "Image_subsets" / names[cam] / f"{(frame - 1) * 5:08d}.png"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for c, f, g, (x1, y1, x2, y2) in rows:
            if c != cam or f != frame or g is None:
                continue
            color = (0, 0, 255) if g == gid else (200, 200, 200)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 6 if g == gid else 2)
            cv2.putText(img, str(g), (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.putText(img, names[cam], (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        tiles.append(cv2.resize(img, (960, 540)))
    if not tiles:
        return None
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    path = out_dir / f"handover_frame{frame}_gid{gid}.png"
    cv2.imwrite(str(path), grid)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnostyka bramki i przejść w asocjacji MTMC")
    parser.add_argument("--smoke", action="store_true", help="Strumienie z results/mtmc/smoke")
    parser.add_argument("--no-sensitivity", action="store_true", help="Bez porównania bramki stałej i rosnącej")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--tables-only", action="store_true",
                        help="Tylko tabele .tex z zapisanych gate_summary.yaml i gate_sensitivity.csv")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from run_mtmc_ablation import MODE_LABELS

    if args.tables_only:
        write_tables(MODE_LABELS)
        logging.info("✓ tabele w %s", DIAG_DIR)
        return 0

    protocol = load_protocol()
    params_by_mode = selected_params(protocol, args.smoke)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    final_rows, final_events, final_stream = None, None, None
    for split in ("tuning", "final_eval"):
        stream, _ = load_stream(split, args.smoke)
        summaries[split] = {}
        for mode in MODES:
            rows, events = replay(protocol, stream, mode, params_by_mode[mode])
            write_events(DIAG_DIR / f"events_{split}_{mode}.csv", events)
            summaries[split][mode] = {"params": params_by_mode[mode], **gate_summary(events, protocol["roi"])}
            s = summaries[split][mode]
            logging.info("%-10s %-8s dopasowania=%d (równoczesne %s%%), po przerwie: Δt mediana=%s s, bramka mediana=%s cm",
                         split, mode, s["matched"], s["share_simultaneous_pct"],
                         s["gap_s_after_gap"]["median"], s["gate_cm_after_gap"]["median"])
            if split == "final_eval" and mode == "reid_bev":
                final_rows, final_events, final_stream = rows, events, stream

    doc = {"association_fixed": protocol["association_fixed"], "roi": protocol["roi"], "summary": summaries}
    (DIAG_DIR / "gate_summary.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")

    if not args.no_sensitivity:
        logging.info("Analiza dodatkowa (zakres strojenia): bramka stała vs rosnąca")
        sens = run_sensitivity(protocol, params_by_mode, args.smoke)
        with open(DIAG_DIR / "gate_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sens[0]))
            writer.writeheader()
            writer.writerows(sens)
    write_tables(MODE_LABELS)

    if not args.no_figures and final_rows is not None:
        bev_figure(final_stream, final_rows, protocol, DIAG_DIR / "bev_trajectories.png")
        handover = handover_figure(final_stream, final_rows, final_events, protocol, DIAG_DIR)
        logging.info("✓ rysunki: %s, %s", DIAG_DIR / "bev_trajectories.png", handover)

    logging.info("✓ %s", DIAG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
