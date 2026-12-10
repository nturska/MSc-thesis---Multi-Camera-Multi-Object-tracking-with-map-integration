#!/usr/bin/env python3
"""
Dodatkowe eksperymenty MTMC po pierwotnej zamrożonej ocenie (komentarz promotora).

Etapy:
    tune-vmax       siatka v_max na zakresie strojenia (1--200), przy zamrożonych progach
                    d_BEV,max / d_wyg,max; wybór według MTMC_IDF1 (remis: MTMC_HOTA)
    final-vmax      dodatkowa ocena wariantów z BEV na 201--400 przy wybranym v_max
                    (nie zastępuje pierwotnej oceny z v_max = 200)
    extract-no-mog2 ekstrakcja strumienia bez walidacji MOG2 (osobny katalog cache)
    mog2-ablation   ocena końcowej konfiguracji po dostrojeniu v_max (BEV bez Re-ID
                    w asocjacji globalnej, progi z selected_vmax.yaml) na strumieniu
                    z MOG2 i bez; porównanie metryk i czasu ekstrakcji

Użycie (na serwerze, z istniejącym results/mtmc/cache):
    python run.py mtmc-followup tune-vmax
    python run.py mtmc-followup final-vmax
    python run.py mtmc-followup extract-no-mog2 --split final_eval
    python run.py mtmc-followup mog2-ablation
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

SYSTEM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SYSTEM_DIR))

from run_mtmc_ablation import (  # noqa: E402
    METRIC_FIELDS,
    MODE_LABELS,
    OUT_DIR,
    SPLITS,
    _fmt,
    _key,
    assert_clean,
    check_homographies,
    extract_config,
    frame_range,
    load_protocol,
    load_stream,
    score,
    write_csv,
)
from src.config import save_config  # noqa: E402
from src.protocol import (  # noqa: E402
    config_fingerprint,
    file_sha256,
    git_info,
    hardware_info,
    package_versions,
    utc_now,
)
FOLLOWUP_DIR = OUT_DIR / "followup"
# Wartości ustalone przed uruchomieniem: 0 = bramka stała; 140 ≈ prędkość marszu 1,4 m/s;
# 200 = wartość pierwotnego protokołu; 50 i 100 = wartości pośrednie.
VMAX_GRID_CMS = (0.0, 50.0, 100.0, 140.0, 200.0)
BEV_MODES = ("bev", "reid_bev")


def selected_path(smoke: bool) -> Path:
    return OUT_DIR / ("smoke" if smoke else "") / "tuning" / "selected.yaml"


def load_selected(protocol: dict[str, Any], smoke: bool) -> dict[str, Any]:
    path = selected_path(smoke)
    if not path.is_file():
        raise SystemExit(f"[ERROR] Brak {path}. Najpierw: python run.py mtmc-ablation tune")
    selected = yaml.safe_load(path.read_text(encoding="utf-8"))
    if selected["provenance"]["protocol_sha256"] != protocol["_sha256"]:
        raise SystemExit("[ERROR] Protokół MTMC zmienił się po strojeniu — powtórz `tune`.")
    return selected


def cache_paths_tagged(split: str, tag: str, smoke: bool = False) -> tuple[Path, Path]:
    base = OUT_DIR / ("smoke" if smoke else tag) / split
    return base / "observations.pkl", base / "manifest.json"


def load_stream_tagged(split: str, tag: str, smoke: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    dump, manifest_path = cache_paths_tagged(split, tag, smoke)
    if not dump.is_file():
        raise SystemExit(f"[ERROR] Brak {dump}. Najpierw: python run.py mtmc-followup extract-no-mog2")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if file_sha256(dump) != manifest["observations_sha256"]:
        raise SystemExit(f"[ERROR] {dump} nie zgadza się z manifestem")
    with open(dump, "rb") as f:
        return pickle.load(f), manifest


def timing_summary(manifest: dict[str, Any]) -> dict[str, float | None]:
    """Średnie ważone liczbą klatek [ms] z timing_per_camera w manifeście ekstrakcji."""
    cams = manifest.get("timing_per_camera") or {}
    if not cams:
        return {"det_ms": None, "mog2_ms": None, "sct_ms": None, "reid_ms": None, "total_ms": None, "fps": None}
    det = mog2 = sct = reid = frames = 0.0
    for t in cams.values():
        n = float(t.get("frames") or 0)
        if n <= 0:
            continue
        frames += n
        det += 1000.0 * float(t.get("det_s") or 0.0)
        mog2 += 1000.0 * float(t.get("motion_s") or 0.0)
        sct += 1000.0 * float(t.get("sct_s") or 0.0)
        reid += 1000.0 * float(t.get("reid_s") or 0.0)
    if frames <= 0:
        return {"det_ms": None, "mog2_ms": None, "sct_ms": None, "reid_ms": None, "total_ms": None, "fps": None}
    total = (det + mog2 + sct + reid) / frames
    return {
        "det_ms": round(det / frames, 1),
        "mog2_ms": round(mog2 / frames, 1),
        "sct_ms": round(sct / frames, 1),
        "reid_ms": round(reid / frames, 1),
        "total_ms": round(total, 1),
        "fps": round(1000.0 / total, 1) if total > 0 else None,
    }


# ---------------------------------------------------------------------------
# v_max
# ---------------------------------------------------------------------------

def run_tune_vmax(protocol: dict[str, Any], *, smoke: bool) -> None:
    selected = load_selected(protocol, smoke)
    stream, manifest = load_stream("tuning", smoke)
    out = FOLLOWUP_DIR / ("smoke" if smoke else "") / "vmax"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    grid = (0.0, 200.0) if smoke else VMAX_GRID_CMS
    for mode in BEV_MODES:
        base = dict(selected["modes"][mode]["params"])
        for v_max in grid:
            params = {**base, "max_speed": float(v_max)}
            tag = f"{mode}_vmax{v_max:g}"
            metrics = score(protocol, stream, manifest, mode, params, out / "work" / tag)
            rows.append({"mode": mode, "max_speed": float(v_max), "params": json.dumps(params, sort_keys=True), **metrics})
            logging.info("  %-8s v_max=%-5g MTMC IDF1=%s HOTA=%s", mode, v_max,
                         metrics["MTMC_IDF1"], metrics["MTMC_HOTA"])

    grid_csv = out / "vmax_grid.csv"
    write_csv(grid_csv, rows, ["mode", "max_speed", "params", *METRIC_FIELDS])

    order = [protocol["selection"]["metric"], *protocol["selection"].get("tie_break", [])]
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        cur = best.get(row["mode"])
        if cur is None or [_key(row, m) for m in order] > [_key(cur, m) for m in order]:
            best[row["mode"]] = row

    selected_vmax = {
        "selection": protocol["selection"],
        "vmax_grid_cm_s": list(grid),
        "note": (
            "Dodatkowe strojenie wcześniej pominiętego parametru v_max przy zamrożonych "
            "progach d_BEV,max / d_wyg,max z pierwotnego selected.yaml. Nie zastępuje "
            "pierwotnej oceny z v_max = 200 cm/s."
        ),
        "frame_range": manifest["frame_range"],
        "modes": {
            mode: {
                "params": json.loads(r["params"]),
                "max_speed": float(r["max_speed"]),
                "tuning": {m: r[m] for m in METRIC_FIELDS},
            }
            for mode, r in best.items()
        },
        "provenance": {
            "protocol_sha256": protocol["_sha256"],
            "observations_sha256": manifest["observations_sha256"],
            "selected_yaml_sha256": file_sha256(selected_path(smoke)),
            "grid_csv_sha256": file_sha256(grid_csv),
            "git": git_info(),
            "created_at": utc_now(),
        },
    }
    (out / "selected_vmax.yaml").write_text(
        yaml.safe_dump(selected_vmax, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (out / "vmax_tuning_table.tex").write_text(vmax_tuning_tex(rows, best), encoding="utf-8")
    logging.info("✓ Wybrane v_max: %s", {m: best[m]["max_speed"] for m in best})


def run_final_vmax(protocol: dict[str, Any], *, smoke: bool, force: bool, reason: str | None, allow_dirty: bool) -> None:
    out = FOLLOWUP_DIR / ("smoke" if smoke else "") / "vmax"
    selected_vmax_path = out / "selected_vmax.yaml"
    if not selected_vmax_path.is_file():
        raise SystemExit(f"[ERROR] Brak {selected_vmax_path}. Najpierw: python run.py mtmc-followup tune-vmax")
    manifest_path = out / "final_vmax_manifest.json"
    if manifest_path.is_file() and not smoke:
        if not (force and reason):
            raise SystemExit(
                f"[ERROR] Dodatkowa ocena v_max już wykonana ({manifest_path}). "
                "Ponownie tylko z --force --reason \"…\"."
            )
        logging.warning("Ponowna dodatkowa ocena v_max: %s", reason)
    assert_clean(git_info(), allow_dirty or smoke)

    selected_vmax = yaml.safe_load(selected_vmax_path.read_text(encoding="utf-8"))
    if selected_vmax["provenance"]["protocol_sha256"] != protocol["_sha256"]:
        raise SystemExit("[ERROR] Protokół MTMC zmienił się po strojeniu v_max.")
    stream, manifest = load_stream("final_eval", smoke)
    rows = []
    for mode in BEV_MODES:
        params = selected_vmax["modes"][mode]["params"]
        metrics = score(protocol, stream, manifest, mode, params, out / "final_work" / mode)
        rows.append({
            "mode": mode,
            "max_speed": float(selected_vmax["modes"][mode]["max_speed"]),
            "params": json.dumps(params, sort_keys=True),
            **metrics,
        })
        logging.info("  %-8s v_max=%g MTMC IDF1=%s", mode, selected_vmax["modes"][mode]["max_speed"],
                     metrics["MTMC_IDF1"])

    write_csv(out / "final_vmax.csv", rows, ["mode", "max_speed", "params", *METRIC_FIELDS])
    (out / "final_vmax_table.tex").write_text(vmax_final_tex(rows), encoding="utf-8")
    manifest_path.write_text(
        json.dumps({
            "kind": "additional_eval_after_vmax_tuning",
            "frame_range": manifest["frame_range"],
            "observations_sha256": manifest["observations_sha256"],
            "selected_vmax_sha256": file_sha256(selected_vmax_path),
            "protocol_sha256": protocol["_sha256"],
            "git": git_info(),
            "created_at": utc_now(),
            "force_reason": reason,
        }, indent=2),
        encoding="utf-8",
    )
    logging.info("✓ Dodatkowa ocena v_max: %s", out / "final_vmax.csv")


def vmax_tuning_tex(rows: list[dict[str, Any]], best: dict[str, dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Strojenie $v_{\max}$ na zakresie strojenia WILDTRACK (klatki 1--200) przy zamrożonych progach asocjacji. Pogrubiono wartość wybraną według wielokamerowego IDF1. Źródło: opracowanie własne.}",
        r"  \label{tab:mtmc_vmax_strojenie}",
        r"  \small",
        r"  \begin{tabular}{lrrrrrr}",
        r"    \toprule",
        r"    Wariant & $v_{\max}$ [cm/s] & IDF1 & HOTA & AssA & Global ID & Przejścia [\%] \\",
        r"    \midrule",
    ]
    for r in rows:
        is_best = best.get(r["mode"]) is not None and float(best[r["mode"]]["max_speed"]) == float(r["max_speed"])

        def cell(x: Any, d: int = 2, *, _best: bool = is_best) -> str:
            text = _fmt(x, d)
            return rf"\textbf{{{text}}}" if _best else text

        lines.append(
            f"    {MODE_LABELS[r['mode']]} & {cell(r['max_speed'], 0)} & {cell(r['MTMC_IDF1'])} & "
            f"{cell(r['MTMC_HOTA'])} & {cell(r['MTMC_AssA'])} & {cell(r['MTMC_IDs'], 0)} & "
            f"{cell(r['handover_acc'], 1)} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def vmax_final_tex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Dodatkowa ocena wariantów z~BEV na zakresie ewaluacji końcowej (klatki 201--400) po dostrojeniu $v_{\max}$. Nie zastępuje pierwotnej oceny z~$v_{\max}$ = 200~cm/s. Źródło: opracowanie własne.}",
        r"  \label{tab:mtmc_vmax_ocena}",
        r"  \small",
        r"  \begin{tabular}{lrrrrrr}",
        r"    \toprule",
        r"    Wariant & $v_{\max}$ [cm/s] & IDF1\textsubscript{MTMC} & HOTA\textsubscript{MTMC} & AssA & IDSW & Przejścia [\%] \\",
        r"    \midrule",
    ]
    for r in rows:
        lines.append(
            f"    {MODE_LABELS[r['mode']]} & {_fmt(r['max_speed'], 0)} & {_fmt(r['MTMC_IDF1'])} & "
            f"{_fmt(r['MTMC_HOTA'])} & {_fmt(r['MTMC_AssA'])} & {_fmt(r['MTMC_IDSW'], 0)} & "
            f"{_fmt(r['handover_acc'], 1)} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MOG2
# ---------------------------------------------------------------------------

def run_extract_no_mog2(protocol: dict[str, Any], split: str, *, smoke_frames: int | None, allow_dirty: bool) -> None:
    """Jak extract, ale motion_validation.enabled = false i zapis do results/mtmc/cache_no_mog2/."""
    git = git_info()
    assert_clean(git, allow_dirty or smoke_frames is not None)
    check_homographies(protocol)
    rng = frame_range(protocol, split, smoke_frames)
    dump, manifest_path = cache_paths_tagged(split, "cache_no_mog2", smoke_frames is not None)
    dump.parent.mkdir(parents=True, exist_ok=True)

    # Podmieniamy ścieżki w extract_config przez tymczasową kopię protokołu nie jest potrzebna —
    # budujemy config ręcznie jak w run_extract, z wyłączonym MOG2.
    cfg, frozen = extract_config(protocol, split, rng, dump)
    cfg["motion_validation"] = {**cfg.get("motion_validation", {}), "enabled": False}
    cfg["experiment"]["tracker_name"] = f"mtmc/extract_no_mog2_{split}"

    cfg_path = dump.parent / "run_config.yaml"
    save_config(cfg, cfg_path)
    logging.info("Ekstrakcja bez MOG2 %s: klatki %d..%d → %s", split, *rng, dump.parent)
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
        "motion_validation_enabled": False,
        "observations_sha256": file_sha256(dump),
        "source_config": protocol["source_config"],
        "frozen_id": frozen.get("frozen_id"),
        "frozen_config_sha": frozen.get("config_sha"),
        "extract_config_sha": config_fingerprint(cfg),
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


def run_mog2_ablation(protocol: dict[str, Any], *, smoke: bool, force: bool, reason: str | None, allow_dirty: bool) -> None:
    """Porównanie końcowej konfiguracji (BEV, v_max z selected_vmax) ze strumieniem z MOG2 i bez."""
    out = FOLLOWUP_DIR / ("smoke" if smoke else "") / "mog2"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and not smoke:
        if not (force and reason):
            raise SystemExit(
                f"[ERROR] Ablacja MOG2 już wykonana ({manifest_path}). "
                "Ponownie tylko z --force --reason \"…\"."
            )
        logging.warning("Ponowna ablacja MOG2: %s", reason)
    assert_clean(git_info(), allow_dirty or smoke)

    selected_vmax_path = FOLLOWUP_DIR / ("smoke" if smoke else "") / "vmax" / "selected_vmax.yaml"
    if not selected_vmax_path.is_file():
        raise SystemExit(f"[ERROR] Brak {selected_vmax_path}. Najpierw: python run.py mtmc-followup tune-vmax")
    selected_vmax = yaml.safe_load(selected_vmax_path.read_text(encoding="utf-8"))
    # Po dostrojeniu v_max najlepszy wariant to BEV bez Re-ID w asocjacji globalnej.
    mode = "bev"
    params = dict(selected_vmax["modes"][mode]["params"])
    v_max = float(params.get("max_speed", selected_vmax["modes"][mode].get("max_speed", 0.0)))

    stream_on, man_on = load_stream("final_eval", smoke)
    stream_off, man_off = load_stream_tagged("final_eval", "cache_no_mog2", smoke)

    rows = []
    for label, stream, man, tag in (
        ("z MOG2", stream_on, man_on, "with_mog2"),
        ("bez MOG2", stream_off, man_off, "without_mog2"),
    ):
        metrics = score(protocol, stream, man, mode, params, out / "work" / tag)
        timing = timing_summary(man)
        row = {
            "variant": label,
            "mode": mode,
            "params": json.dumps({**protocol["association_fixed"], **params}, sort_keys=True),
            "observations_sha256": man["observations_sha256"],
            **metrics,
            **timing,
        }
        rows.append(row)
        logging.info(
            "  %-8s MTMC IDF1=%s HOTA=%s handover=%.2f total=%.1f ms FPS=%s",
            label, metrics["MTMC_IDF1"], metrics["MTMC_HOTA"],
            float(metrics.get("handover_acc") or 0.0),
            timing["total_ms"] or -1, timing["fps"],
        )

    write_csv(
        out / "mog2_ablation.csv",
        rows,
        ["variant", "mode", "params", *METRIC_FIELDS, "det_ms", "mog2_ms", "sct_ms", "reid_ms", "total_ms", "fps"],
    )
    (out / "mog2_ablation_table.tex").write_text(mog2_tex(rows, v_max=v_max), encoding="utf-8")
    manifest_path.write_text(
        json.dumps({
            "kind": "mog2_ablation_final_bev_vmax",
            "mode": mode,
            "params": params,
            "max_speed": v_max,
            "frame_range": man_on["frame_range"],
            "with_mog2_sha256": man_on["observations_sha256"],
            "without_mog2_sha256": man_off["observations_sha256"],
            "selected_vmax_sha256": file_sha256(selected_vmax_path),
            "protocol_sha256": protocol["_sha256"],
            "git": git_info(),
            "created_at": utc_now(),
            "force_reason": reason,
        }, indent=2),
        encoding="utf-8",
    )
    logging.info("✓ Ablacja MOG2: %s", out / "mog2_ablation.csv")


def mog2_tex(rows: list[dict[str, Any]], *, v_max: float) -> str:
    v_max_str = f"{v_max:g}"
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        (
            r"  \caption{Ablacja walidacji detekcji maską MOG2 dla końcowej konfiguracji asocjacji "
            r"globalnej WILDTRACK (BEV bez Re-ID w~asocjacji globalnej, klatki 201--400, "
            rf"$d_{{BEV,\max}}$ = 150~cm, $v_{{\max}}$ = {v_max_str}~cm/s). Tracklety lokalne "
            r"pochodzą z~TrackTrack z~OSNet. Czas -- średnia ważona liczbą klatek na kamerę. "
            r"Źródło: opracowanie własne.}"
        ),
        r"  \label{tab:mtmc_mog2}",
        r"  \small",
        r"  \begin{tabular}{lrrrrrrr}",
        r"    \toprule",
        r"    Wariant & IDF1 & HOTA & AssA & IDSW & MOG2 [ms] & Razem [ms] & FPS \\",
        r"    \midrule",
    ]
    for r in rows:
        lines.append(
            f"    {r['variant']} & {_fmt(r['MTMC_IDF1'])} & {_fmt(r['MTMC_HOTA'])} & "
            f"{_fmt(r['MTMC_AssA'])} & {_fmt(r['MTMC_IDSW'], 0)} & {_fmt(r['mog2_ms'], 1)} & "
            f"{_fmt(r['total_ms'], 1)} & {_fmt(r['fps'], 1)} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dodatkowe eksperymenty MTMC: v_max i ablacja MOG2")
    parser.add_argument(
        "stage",
        choices=["tune-vmax", "final-vmax", "extract-no-mog2", "mog2-ablation"],
    )
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="final_eval",
                        help="Zakres dla extract-no-mog2 (domyślnie tylko ewaluacja końcowa)")
    parser.add_argument("--smoke", type=int, metavar="N", default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reason", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    protocol = load_protocol()
    smoke = args.smoke is not None

    if args.stage == "tune-vmax":
        run_tune_vmax(protocol, smoke=smoke)
    elif args.stage == "final-vmax":
        run_final_vmax(protocol, smoke=smoke, force=args.force, reason=args.reason, allow_dirty=args.allow_dirty)
    elif args.stage == "extract-no-mog2":
        splits = SPLITS if args.split == "all" else [args.split]
        for split in splits:
            run_extract_no_mog2(protocol, split, smoke_frames=args.smoke, allow_dirty=args.allow_dirty)
    elif args.stage == "mog2-ablation":
        run_mog2_ablation(protocol, smoke=smoke, force=args.force, reason=args.reason, allow_dirty=args.allow_dirty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
