#!/usr/bin/env python3
"""
Ablacja systemu wielokamerowego na WILDTRACK (configs/mtmc_protocol.yaml).

Etapy:
    extract     detekcja + SCT + cechy Re-ID + rzut na plan dla obu zakresów klatek (GPU)
    tune        siatka progów każdego wariantu na zakresie strojenia, wybór i zapis progów
    final-eval  jednokrotna ocena wybranych wariantów na zakresie ewaluacji końcowej
    all         extract → tune → final-eval

Warianty asocjacji globalnej: none, reid, bev, reid_bev (src/mtmc_association.py).
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import logging
import math
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SYSTEM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SYSTEM_DIR))

from src.config import save_config  # noqa: E402
from src.mtmc_association import MODES, associate_stream  # noqa: E402
from src.mtmc_eval import evaluate, load_gt, rows_to_tracks  # noqa: E402
from src.protocol import config_fingerprint, file_sha256, git_info, hardware_info, package_versions, utc_now  # noqa: E402
from src.wildtrack_geometry import CAMERA_NAMES  # noqa: E402

PROTOCOL_PATH = SYSTEM_DIR / "configs" / "mtmc_protocol.yaml"
OUT_DIR = SYSTEM_DIR / "results" / "mtmc"
SPLITS = ("tuning", "final_eval")
MODE_LABELS = {
    "none": "Bez asocjacji globalnej",
    "reid": "Re-ID (brak BEV w asocjacji)",
    "bev": "BEV (brak Re-ID w asocjacji)",
    "reid_bev": "Re-ID + BEV w asocjacji",
}
METRIC_FIELDS = [
    "MTMC_IDF1", "MTMC_HOTA", "MTMC_AssA", "MTMC_DetA", "MTMC_MOTA", "MTMC_IDSW", "MTMC_IDs", "GT_IDs",
    "SCT_IDF1", "SCT_HOTA", "SCT_AssA", "SCT_DetA", "SCT_MOTA", "SCT_IDSW",
    "handover_events", "handover_acc", "cross_cam_pairs", "cross_cam_consistency", "ids_per_person",
    "assoc_ms_per_frame",
]


def load_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["_sha256"] = file_sha256(path)
    return doc


def cache_paths(split: str, smoke: bool = False) -> tuple[Path, Path]:
    base = OUT_DIR / ("smoke" if smoke else "cache") / split
    return base / "observations.pkl", base / "manifest.json"


def frame_range(protocol: dict[str, Any], split: str, max_frames: int | None = None) -> tuple[int, int]:
    first, last = map(int, protocol["frames"][split])
    if max_frames is not None:
        last = min(last, first + max_frames - 1)
    return first, last


def check_homographies(protocol: dict[str, Any]) -> dict[str, str]:
    hdir = SYSTEM_DIR / protocol["homography_dir"]
    shas = {}
    for cam in CAMERA_NAMES:
        path = hdir / f"{cam}.npy"
        if not path.is_file() or np.allclose(np.load(path), np.eye(3)):
            raise SystemExit(
                f"[ERROR] Brak poprawnej homografii {path} (brak pliku albo macierz jednostkowa). "
                "Uruchom: python run.py wildtrack-calibrate"
            )
        shas[cam] = file_sha256(path)
    return shas


def assert_clean(git: dict[str, Any], allow_dirty: bool) -> None:
    if git["dirty"] and not allow_dirty:
        raise SystemExit(f"[ERROR] Niezatwierdzone zmiany w kodzie: {git['dirty_files']}. Zatwierdź je albo użyj --allow-dirty.")


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

def extract_config(protocol: dict[str, Any], split: str, rng: tuple[int, int], dump: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    frozen = yaml.safe_load((SYSTEM_DIR / protocol["source_config"]).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(frozen["config"])
    cfg["experiment"].update({"dataset": "wildtrack", "seq_name": "WILDTRACK", "tracker_name": f"mtmc/extract_{split}"})
    wild = cfg["datasets"]["wildtrack"]
    wild["output_ids"] = "global"
    wild["homography_dir"] = protocol["homography_dir"]
    cfg["mtmc"] = {"association": "none", "frame_range": list(rng), "dump_observations": str(dump)}
    return cfg, frozen


def run_extract(protocol: dict[str, Any], split: str, *, smoke_frames: int | None, allow_dirty: bool) -> None:
    git = git_info()
    assert_clean(git, allow_dirty or smoke_frames is not None)
    homography_sha = check_homographies(protocol)
    rng = frame_range(protocol, split, smoke_frames)
    dump, manifest_path = cache_paths(split, smoke_frames is not None)
    dump.parent.mkdir(parents=True, exist_ok=True)
    cfg, frozen = extract_config(protocol, split, rng, dump)
    cfg_path = dump.parent / "run_config.yaml"
    save_config(cfg, cfg_path)

    logging.info("Ekstrakcja %s: klatki %d..%d", split, *rng)
    t0 = time.perf_counter()
    cmd = [sys.executable, str(SYSTEM_DIR / "main.py"), "--config", str(cfg_path), "--dataset", "wildtrack"]
    subprocess.run(cmd, cwd=str(SYSTEM_DIR), check=True)
    wall = time.perf_counter() - t0

    timing_dir = SYSTEM_DIR / "results" / cfg["experiment"]["tracker_name"] / "timing"
    timing = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(timing_dir.glob("*.json"))}
    manifest = {
        "split": split,
        "frame_range": list(rng),
        "smoke": smoke_frames is not None,
        "observations_sha256": file_sha256(dump),
        "source_config": protocol["source_config"],
        "frozen_id": frozen.get("frozen_id"),
        "frozen_config_sha": frozen.get("config_sha"),
        "extract_config_sha": config_fingerprint(cfg),
        "homography_sha256": homography_sha,
        "protocol_sha256": protocol["_sha256"],
        "git": git,
        "packages": package_versions(),
        "hardware": hardware_info(),
        "timing_per_camera": timing,
        "wall_time_s": round(wall, 1),
        "created_at": utc_now(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info("✓ %s (%.0f s)", dump, wall)


# ---------------------------------------------------------------------------
# ocena jednego wariantu
# ---------------------------------------------------------------------------

def load_stream(split: str, smoke: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    dump, manifest_path = cache_paths(split, smoke)
    if not dump.is_file():
        raise SystemExit(f"[ERROR] Brak {dump}. Najpierw: python run.py mtmc-ablation extract")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if file_sha256(dump) != manifest["observations_sha256"]:
        raise SystemExit(f"[ERROR] {dump} nie zgadza się z manifestem (zmieniony plik?)")
    with open(dump, "rb") as f:
        return pickle.load(f), manifest


def score(protocol, stream, manifest, mode: str, params: dict[str, Any], work: Path) -> dict[str, Any]:
    rng = tuple(manifest["frame_range"])
    camera_names = {c["id"]: c["name"] for c in stream["cameras"]}
    all_params = {**protocol["association_fixed"], **params}
    t0 = time.perf_counter()
    rows = associate_stream(stream["frames"], mode, all_params, roi=protocol["roi"])
    assoc_s = time.perf_counter() - t0
    gt = load_gt(SYSTEM_DIR / protocol["data_root"], rng)
    pred = rows_to_tracks(rows, camera_names, rng)
    if work.exists():
        shutil.rmtree(work)
    metrics = evaluate(work, gt, pred, rng)
    n_frames = max(len(stream["frames"]), 1)
    metrics["assoc_ms_per_frame"] = round(1000.0 * assoc_s / n_frames, 3)
    return metrics


def grid_points(protocol: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    spec = protocol["grid"].get(mode) or {}
    keys = sorted(spec)
    return [dict(zip(keys, values)) for values in itertools.product(*(spec[k] for k in keys))]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _key(row: dict[str, Any], metric: str) -> float:
    value = row.get(metric)
    return -math.inf if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def select(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Najlepszy punkt siatki per wariant; remisy — kolejne metryki, potem kolejność siatki."""
    rule = protocol["selection"]
    order = [rule["metric"], *rule.get("tie_break", [])]
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        current = best.get(row["mode"])
        if current is None or [_key(row, m) for m in order] > [_key(current, m) for m in order]:
            best[row["mode"]] = row
    return best


# ---------------------------------------------------------------------------
# tune / final-eval
# ---------------------------------------------------------------------------

def run_tune(protocol: dict[str, Any], *, smoke: bool) -> None:
    stream, manifest = load_stream("tuning", smoke)
    out = OUT_DIR / ("smoke" if smoke else "") / "tuning"
    rows = []
    for mode in MODES:
        points = grid_points(protocol, mode)
        for params in points[:1] if smoke else points:
            tag = "_".join(f"{k}{v:g}" for k, v in params.items()) or "default"
            metrics = score(protocol, stream, manifest, mode, params, out / "work" / f"{mode}__{tag}")
            rows.append({"mode": mode, "params": json.dumps(params, sort_keys=True), **metrics})
            logging.info("  %-8s %-40s MTMC IDF1=%s HOTA=%s przejścia=%s%%", mode, tag,
                         metrics["MTMC_IDF1"], metrics["MTMC_HOTA"], metrics["handover_acc"])
    grid_csv = out / "grid.csv"
    write_csv(grid_csv, rows, ["mode", "params", *METRIC_FIELDS])
    best = select(rows, protocol)
    selected = {
        "selection": protocol["selection"],
        "frame_range": manifest["frame_range"],
        "modes": {mode: {"params": json.loads(r["params"]), "tuning": {m: r[m] for m in METRIC_FIELDS}} for mode, r in best.items()},
        "provenance": {
            "protocol_sha256": protocol["_sha256"],
            "observations_sha256": manifest["observations_sha256"],
            "grid_csv_sha256": file_sha256(grid_csv),
            "git": git_info(),
            "created_at": utc_now(),
        },
    }
    (out / "selected.yaml").write_text(yaml.safe_dump(selected, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out / "tuning_table.tex").write_text(tuning_table_tex(best), encoding="utf-8")
    logging.info("✓ Wybrane progi: %s", out / "selected.yaml")


def run_final(protocol: dict[str, Any], *, smoke: bool, force: bool, reason: str | None, allow_dirty: bool) -> None:
    out = OUT_DIR / ("smoke" if smoke else "") / "final"
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and not smoke:
        if not (force and reason):
            raise SystemExit(f"[ERROR] Ewaluacja końcowa MTMC już wykonana ({manifest_path}). Ponownie tylko z --force --reason \"…\".")
        logging.warning("Ponowna ewaluacja końcowa MTMC: %s", reason)
    git = git_info()
    assert_clean(git, allow_dirty or smoke)
    selected_path = OUT_DIR / ("smoke" if smoke else "") / "tuning" / "selected.yaml"
    if not selected_path.is_file():
        raise SystemExit(f"[ERROR] Brak {selected_path}. Najpierw: python run.py mtmc-ablation tune")
    selected = yaml.safe_load(selected_path.read_text(encoding="utf-8"))
    if selected["provenance"]["protocol_sha256"] != protocol["_sha256"]:
        raise SystemExit("[ERROR] Protokół MTMC zmienił się po strojeniu — powtórz `tune`.")

    stream, manifest = load_stream("final_eval", smoke)
    rows = []
    for mode in MODES:
        params = selected["modes"][mode]["params"]
        metrics = score(protocol, stream, manifest, mode, params, out / mode)
        rows.append({"mode": mode, "params": json.dumps(params, sort_keys=True), **metrics})
        logging.info("  %-8s MTMC IDF1=%s HOTA=%s przejścia=%s%%", mode, metrics["MTMC_IDF1"], metrics["MTMC_HOTA"], metrics["handover_acc"])
    write_csv(out / "results.csv", rows, ["mode", "params", *METRIC_FIELDS])
    (out / "final_table.tex").write_text(final_table_tex(rows, manifest["frame_range"]), encoding="utf-8")
    history = []
    if manifest_path.is_file():
        history = json.loads(manifest_path.read_text(encoding="utf-8")).get("history", [])
    doc = {
        "frame_range": manifest["frame_range"],
        "selected_sha256": file_sha256(selected_path),
        "observations_sha256": manifest["observations_sha256"],
        "protocol_sha256": protocol["_sha256"],
        "git": git,
        "created_at": utc_now(),
        "reason": reason,
        "history": history + [{"created_at": utc_now(), "reason": reason}],
    }
    manifest_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    logging.info("✓ Wyniki końcowe MTMC: %s", out / "results.csv")


# ---------------------------------------------------------------------------
# tabele LaTeX
# ---------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}".replace(".", ",")


def _params_tex(params: dict[str, Any]) -> str:
    parts = []
    if "max_visual_cost" in params:
        parts.append(f"$d_{{wyg}} \\le {_fmt(params['max_visual_cost'], 1)}$")
    if "max_spatial_dist" in params:
        parts.append(f"$d_{{BEV}} \\le {params['max_spatial_dist']:g}$~cm")
    return ", ".join(parts) or "--"


def tuning_table_tex(best: dict[str, dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Progi asocjacji globalnej wybrane na zakresie strojenia WILDTRACK (klatki 1--200) według wielokamerowego IDF1. Źródło: opracowanie własne.}",
        r"  \label{tab:mtmc_strojenie}",
        r"  \small",
        r"  \begin{tabular}{llrrr}",
        r"    \toprule",
        r"    Wariant & Progi & IDF1\textsubscript{MTMC} [\%] & HOTA\textsubscript{MTMC} [\%] & Przejścia [\%] \\",
        r"    \midrule",
    ]
    for mode in MODES:
        if mode not in best:
            continue
        r = best[mode]
        lines.append(f"    {MODE_LABELS[mode]} & {_params_tex(json.loads(r['params']))} & {_fmt(r['MTMC_IDF1'])} & {_fmt(r['MTMC_HOTA'])} & {_fmt(r['handover_acc'], 1)} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def final_table_tex(rows: list[dict[str, Any]], rng: list[int]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{Ablacja asocjacji globalnej na zakresie ewaluacji końcowej WILDTRACK (klatki {rng[0]}--{rng[1]}, 7 kamer). Detekcja, tracker SCT i~cechy Re-ID identyczne we wszystkich wariantach. MTMC -- metryki liczone łącznie dla wszystkich kamer; SCT -- kamery oceniane osobno, wynik łączny COMBINED narzędzia TrackEval. Źródło: opracowanie własne.}}",
        r"  \label{tab:mtmc_ablacja}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lrrrrrrrr}",
        r"    \toprule",
        r"    Wariant & IDF1\textsubscript{MTMC} & HOTA\textsubscript{MTMC} & AssA\textsubscript{MTMC} & IDSW\textsubscript{MTMC} & Przejścia [\%] & Zgodność [\%] & Global ID / osobę & IDF1\textsubscript{SCT} \\",
        r"    \midrule",
    ]
    for r in rows:
        lines.append(
            f"    {MODE_LABELS[r['mode']]} & {_fmt(r['MTMC_IDF1'])} & {_fmt(r['MTMC_HOTA'])} & {_fmt(r['MTMC_AssA'])} & "
            f"{_fmt(r['MTMC_IDSW'])} & {_fmt(r['handover_acc'], 1)} & {_fmt(r['cross_cam_consistency'], 1)} & "
            f"{_fmt(r['ids_per_person'])} & {_fmt(r['SCT_IDF1'])} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}%", r"  }", r"\end{table}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ablacja MTMC (WILDTRACK): none / reid / bev / reid_bev")
    parser.add_argument("stage", choices=["extract", "tune", "final-eval", "all"])
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all", help="Zakres klatek dla `extract`")
    parser.add_argument("--smoke", type=int, metavar="N", default=None,
                        help="Smoke test: N pierwszych klatek każdego zakresu, wyniki w results/mtmc/smoke")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reason", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    protocol = load_protocol()
    smoke = args.smoke is not None
    if args.stage in ("extract", "all"):
        for split in (SPLITS if args.split == "all" else [args.split]):
            run_extract(protocol, split, smoke_frames=args.smoke, allow_dirty=args.allow_dirty)
    if args.stage in ("tune", "all"):
        run_tune(protocol, smoke=smoke)
    if args.stage in ("final-eval", "all"):
        run_final(protocol, smoke=smoke, force=args.force, reason=args.reason, allow_dirty=args.allow_dirty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
