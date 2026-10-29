"""
Uruchamianie jednej konfiguracji (detektor, tracker, conf, Re-ID) na liście sekwencji:
main.py per sekwencja → jedno wywołanie TrackEval → wiersze per sekwencja + COMBINED w CSV.

Wspólne dla strojenia (run_tuning.py, run_reid_ablation.py) i ewaluacji końcowej
(run_final_eval.py), żeby oba etapy liczyły metryki identycznie.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import save_config
from src.protocol import SYSTEM_DIR, Protocol, ProtocolError, config_fingerprint, utc_now

RESULTS_DIR = SYSTEM_DIR / "results"
COMBINED = "COMBINED"

# TrackEval pedestrian_detailed.csv: ułamki 0–1 → raportujemy w procentach.
PCT_METRICS: dict[str, str] = {
    "HOTA": "HOTA___AUC",
    "DetA": "DetA___AUC",
    "AssA": "AssA___AUC",
    "LocA": "LocA___AUC",
    "MOTA": "MOTA",
    "MOTP": "MOTP",
    "IDF1": "IDF1",
}
COUNT_METRICS = ["IDSW", "Frag", "MT", "PT", "ML", "CLR_FP", "CLR_FN", "GT_Dets", "Dets", "IDs", "GT_IDs"]

RESULT_FIELDS = [
    "stage",
    "split",
    "run_folder",
    "model",
    "tracker",
    "conf",
    "reid",
    "config_sha",
    "config_sha_no_reid",
    "git_commit",
    "git_dirty",
    "seq",
    *PCT_METRICS.keys(),
    *COUNT_METRICS,
    "n_frames",
    "wall_time_s",
    "det_ms_per_frame",
    "sct_ms_per_frame",
    "reid_ms_per_frame",
    "proc_fps",
    "status",
    "error",
    "timestamp",
]

# Trackery, w których OSNet nie wpływa na ID w trybie output_ids=sct:
# ByteTrack nie ma gałęzi wyglądu, BoostTrack++ ma ją wyłączoną (boosttrackpp.use_embedding=false).
TRACKERS_WITHOUT_REID = {"ByteTrack", "BoostTrack++"}


@dataclass(frozen=True)
class Candidate:
    model: str
    tracker: str
    conf: float
    reid: str

    @classmethod
    def effective(cls, model: str, tracker: str, conf: float, reid: str) -> Candidate:
        """Trackery bez gałęzi wyglądu zapisujemy jako `none` — faktycznie użyty wariant."""
        reid_eff = "none" if tracker in TRACKERS_WITHOUT_REID else str(reid).lower()
        return cls(model=model, tracker=tracker, conf=float(conf), reid=reid_eff)


def set_reid(cfg: dict[str, Any], extractor: str) -> None:
    """Ustawia ekstraktor Re-ID dla SCT i GlobalTracker (`none` = motion-only w obu)."""
    reid = cfg.setdefault("reid", {})
    reid["enabled"] = True
    reid["extractor"] = extractor
    if extractor not in ("none", "vit_legacy"):
        reid.setdefault("benchmark_config", "configs/reid_benchmark.yaml")


def build_run_config(
    base: dict[str, Any],
    protocol: Protocol,
    candidate: Candidate,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.setdefault("detection", {})["model"] = candidate.model
    cfg["detection"]["conf"] = float(candidate.conf)
    cfg.setdefault("sct_tracker", {})["name"] = candidate.tracker
    set_reid(cfg, candidate.reid)
    return prepare_dataset_section(cfg, protocol)


def prepare_dataset_section(cfg: dict[str, Any], protocol: Protocol) -> dict[str, Any]:
    exp = cfg.setdefault("experiment", {})
    exp["dataset"] = "mot17"
    exp["run_all_sequences"] = False
    mot = cfg.setdefault("datasets", {}).setdefault("mot17", {})
    mot["split"] = protocol.split_dir
    try:
        mot["root"] = str(protocol.data_root.relative_to(SYSTEM_DIR))
    except ValueError:
        mot["root"] = str(protocol.data_root)
    return cfg


def candidate_from_config(cfg: dict[str, Any]) -> Candidate:
    return Candidate(
        model=cfg["detection"]["model"],
        tracker=cfg["sct_tracker"]["name"],
        conf=float(cfg["detection"]["conf"]),
        reid=str(cfg.get("reid", {}).get("extractor", "none")),
    )


def run_folder_name(prefix: str, candidate: Candidate, config_sha: str) -> str:
    model = Path(candidate.model).stem.replace(".", "_")
    tracker = "".join(ch if ch.isalnum() or ch in "+-_" else "_" for ch in candidate.tracker)
    return f"{prefix}__{model}__{tracker}__conf{candidate.conf:.2f}__reid-{candidate.reid}__{config_sha[:8]}"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})


def output_ids_of(cfg: dict[str, Any]) -> str:
    return str(cfg.get("datasets", {}).get("mot17", {}).get("output_ids", "global"))


def foreign_runs(rows: list[dict[str, str]], expected_output_ids: str, results_dir: Path = RESULTS_DIR) -> list[str]:
    """Przebiegi z CSV policzone w innym trybie ID niż bieżący (np. stare wyniki z GlobalTracker)."""
    from src.config import load_config

    foreign = []
    for folder in sorted({r["run_folder"] for r in rows if r.get("status") == "ok"}):
        path = results_dir / folder / "run_config.yaml"
        if not path.is_file() or output_ids_of(load_config(path)) != expected_output_ids:
            foreign.append(folder)
    return foreign


def assert_no_foreign_runs(csv_path: Path, expected_output_ids: str, results_dir: Path = RESULTS_DIR) -> None:
    foreign = foreign_runs(read_rows(csv_path), expected_output_ids, results_dir)
    if foreign:
        raise ProtocolError(
            f"{csv_path} zawiera {len(foreign)} przebiegów policzonych w innym trybie ID niż "
            f"output_ids={expected_output_ids!r} (np. {foreign[0]}). Zarchiwizuj stare wyniki "
            "(README: „Archiwizacja wyników”), zanim policzysz nowe."
        )


def completed_rows(rows: list[dict[str, str]], config_sha: str, split: str, seqs: list[str]) -> list[dict[str, str]] | None:
    """Wiersze udanego przebiegu tej konfiguracji na tych sekwencjach albo None."""
    ok = [r for r in rows if r["config_sha"] == config_sha and r["split"] == split and r["status"] == "ok"]
    have = {r["seq"] for r in ok}
    if set(seqs) | {COMBINED} <= have:
        return ok
    return None


# ---------------------------------------------------------------------------
# TrackEval + pomiar czasu
# ---------------------------------------------------------------------------

def parse_trackeval_detailed(path: Path) -> dict[str, dict[str, float]]:
    """{nazwa sekwencji TrackEval lub 'COMBINED': {metryka: wartość}}; procenty dla PCT_METRICS."""
    out: dict[str, dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq = row["seq"]
            metrics: dict[str, float] = {}
            for name, column in PCT_METRICS.items():
                if row.get(column) not in (None, ""):
                    metrics[name] = round(100.0 * float(row[column]), 4)
            for name in COUNT_METRICS:
                if row.get(name) not in (None, ""):
                    metrics[name] = int(round(float(row[name])))
            out[seq] = metrics
    return out


def read_timing(run_dir: Path, seq_folder: str) -> dict[str, float]:
    path = run_dir / "timing" / f"{seq_folder}_cam1.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = int(data.get("frames", 0))
    if frames <= 0:
        return {}
    det, sct, reid = float(data["det_s"]), float(data["sct_s"]), float(data["reid_s"])
    proc = det + float(data.get("motion_s", 0.0)) + sct + reid
    return {
        "n_frames": frames,
        "det_ms_per_frame": round(1000.0 * det / frames, 3),
        "sct_ms_per_frame": round(1000.0 * sct / frames, 3),
        "reid_ms_per_frame": round(1000.0 * reid / frames, 3),
        "proc_fps": round(frames / proc, 3) if proc > 0 else "",
    }


def _run_main(config_path: Path, seq_folder: str, max_frames: int | None) -> float:
    cmd = [sys.executable, str(SYSTEM_DIR / "main.py"), "--config", str(config_path), "--dataset", "mot17", "--seq", seq_folder]
    if max_frames is not None:
        cmd.extend(["--max-frames", str(max_frames)])
    logging.info("  → %s", " ".join(cmd))
    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(SYSTEM_DIR), check=False)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        raise RuntimeError(f"main.py zakończył się kodem {result.returncode} dla {seq_folder}")
    return elapsed


def run_config(
    cfg: dict[str, Any],
    protocol: Protocol,
    *,
    split: str,
    seqs: list[str],
    stage: str,
    prefix: str,
    csv_path: Path,
    git: dict[str, Any],
    max_frames: int | None = None,
    status_ok: str = "ok",
) -> list[dict[str, Any]]:
    """
    Uruchamia konfigurację `cfg` na `seqs` (nazwy bazowe, np. MOT17-02) i dopisuje wiersze do CSV.
    Jeśli ta sama konfiguracja ma już komplet udanych wierszy w CSV — pomija (wznawianie).
    """
    protocol.assert_in_split(seqs, split)
    candidate = candidate_from_config(cfg)
    config_sha = config_fingerprint(cfg)
    config_sha_no_reid = config_fingerprint(cfg, include_reid=False)

    if status_ok == "ok":
        done = completed_rows(read_rows(csv_path), config_sha, split, seqs)
        if done is not None:
            logging.info("  Pomijam (już policzone): %s", done[0]["run_folder"])
            return done

    folder = run_folder_name(prefix, candidate, config_sha)
    run_dir = RESULTS_DIR / folder
    for stale in ("data", "timing"):
        shutil.rmtree(run_dir / stale, ignore_errors=True)
    for stale in run_dir.glob("pedestrian_*"):
        stale.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)

    seq_folders = [protocol.folder_name(s) for s in seqs]
    run_cfg = copy.deepcopy(cfg)
    run_cfg["experiment"]["tracker_name"] = folder
    run_cfg["experiment"]["seq_name"] = seq_folders[0]
    run_cfg["datasets"]["mot17"]["sequences"] = seq_folders
    config_path = run_dir / "run_config.yaml"
    save_config(run_cfg, config_path)

    common = {
        "stage": stage,
        "split": split,
        "run_folder": folder,
        "model": candidate.model,
        "tracker": candidate.tracker,
        "conf": f"{candidate.conf:.2f}",
        "reid": candidate.reid,
        "config_sha": config_sha,
        "config_sha_no_reid": config_sha_no_reid,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "timestamp": utc_now(),
    }

    wall: dict[str, float] = {}
    try:
        for seq, seq_folder in zip(seqs, seq_folders):
            wall[seq] = _run_main(config_path, seq_folder, max_frames)
        from run_eval import run_evaluation

        run_evaluation(config_path=str(config_path), dataset="mot17", seq_name=seq_folders, tracker_name=folder)
        metrics = parse_trackeval_detailed(run_dir / "pedestrian_detailed.csv")
    except Exception as exc:
        logging.exception("Przebieg nieudany: %s", folder)
        rows = [{**common, "seq": seq, "status": "failed", "error": str(exc)} for seq in [*seqs, COMBINED]]
        append_rows(csv_path, rows)
        return rows

    rows: list[dict[str, Any]] = []
    total_frames = 0
    total_wall = 0.0
    for seq, seq_folder in zip(seqs, seq_folders):
        timing = read_timing(run_dir, seq_folder)
        total_frames += int(timing.get("n_frames", 0) or 0)
        total_wall += wall[seq]
        rows.append({
            **common,
            "seq": seq,
            **metrics.get(seq_folder, {}),
            **timing,
            "wall_time_s": round(wall[seq], 3),
            "status": status_ok if seq_folder in metrics else "eval_missing_metrics",
        })
    rows.append({
        **common,
        "seq": COMBINED,
        **metrics.get(COMBINED, {}),
        "n_frames": total_frames or "",
        "wall_time_s": round(total_wall, 3),
        "status": status_ok if COMBINED in metrics else "eval_missing_metrics",
    })
    append_rows(csv_path, rows)
    hota = metrics.get(COMBINED, {}).get("HOTA")
    logging.info("  ✓ %s | HOTA(COMBINED)=%s", folder, hota)
    return rows


def osnet_weights_missing() -> Path | None:
    """Ścieżka brakujących wag OSNet (None, gdy są na miejscu)."""
    import yaml

    bench_path = SYSTEM_DIR / "configs" / "reid_benchmark.yaml"
    with open(bench_path, encoding="utf-8") as f:
        bench = yaml.safe_load(f)
    weights = SYSTEM_DIR / bench["models"]["osnet"]["weights_path"]
    return None if weights.is_file() else weights
