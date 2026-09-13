"""Etap 2: grid ewaluacji end-to-end (dataset × tracker × Re-ID) → CSV + log."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

from reid_eval.feature_extraction import load_reid_config
from reid_eval.tracking_pipeline import run_tracking_combination
from run_eval import run_evaluation
from run_grid_experiments import count_sequence_frames, find_trackeval_metrics

SYSTEM_DIR = Path(__file__).resolve().parents[1]
logger = logging.getLogger("e2e_evaluation")

E2E_FIELDS = [
    "dataset",
    "sequence",
    "detector",
    "tracker",
    "reid_extractor",
    "hota",
    "mota",
    "idf1",
    "idsw",
    "fps",
    "status",
    "error",
    "started",
    "finished",
]


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )


def iter_combinations(cfg: dict, *, smoke: bool = False):
    detector = cfg.get("detector", "yolov8m.pt")
    e2e = cfg.get("e2e", {})
    trackers = list(e2e.get("trackers_with_reid", ["Hybrid-SORT", "Deep_OC-SORT"]))
    extractors = list(e2e.get("reid_extractors", ["osnet"]))
    baseline = e2e.get("baseline", {"tracker": "ByteTrack", "reid_extractor": "none"})
    include_wildtrack = (not smoke) and ("wildtrack" in cfg.get("datasets", {}))

    mot_seqs = list(cfg.get("datasets", {}).get("mot17", {}).get("sequences", ["MOT17-02-FRCNN"]))
    if smoke:
        mot_seqs = mot_seqs[:1]
        extractors = extractors[:1]
        trackers = trackers[:1]

    for seq in mot_seqs:
        yield {
            "dataset": "mot17", "seq_name": seq,
            "tracker": baseline["tracker"], "reid_extractor": baseline["reid_extractor"],
            "detector": detector,
        }
    if include_wildtrack:                                  
        yield {
            "dataset": "wildtrack", "seq_name": None,
            "tracker": baseline["tracker"], "reid_extractor": baseline["reid_extractor"],
            "detector": detector,
        }

    for tracker in trackers:
        for reid in extractors:
            for seq in mot_seqs:
                yield {
                    "dataset": "mot17", "seq_name": seq,
                    "tracker": tracker, "reid_extractor": reid, "detector": detector,
                }
            if include_wildtrack:                            
                yield {
                    "dataset": "wildtrack", "seq_name": None,
                    "tracker": tracker, "reid_extractor": reid, "detector": detector,
                }


def eval_and_metrics(dataset: str, seq_name: str | None, tracker_folder: str) -> dict:
    try:
        if dataset == "wildtrack":
            # ewaluacja wszystkich sekwencji WILDTRACK_C* w folderze trackera
            run_evaluation(dataset="wildtrack", tracker_name=tracker_folder, seq_name=None)
            metrics = find_trackeval_metrics(tracker_folder, "COMBINED")
            if not metrics:
                # spróbuj pierwszej kamery
                metrics = find_trackeval_metrics(tracker_folder, "WILDTRACK_C1")
        else:
            run_evaluation(dataset="mot17", seq_name=seq_name, tracker_name=tracker_folder)
            metrics = find_trackeval_metrics(tracker_folder, seq_name or "")
        return metrics
    except Exception as exc:
        logger.exception("TrackEval failed: %s", exc)
        return {"_error": str(exc)}


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=E2E_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in E2E_FIELDS})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Etap 2 — E2E tracking × Re-ID")
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true", help="1 sekwencja MOT17, 1 ekstraktor, 1 tracker + ByteTrack")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--ensure-wildtrack-mot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatyczna konwersja WILDTRACK GT→MOT. Pomijana automatycznie, "
             "gdy w configu brak datasets.wildtrack.",
    )
    args = parser.parse_args(argv)

    cfg = load_reid_config(args.config)
    log_path = SYSTEM_DIR / cfg["paths"]["log_file"]
    setup_logging(log_path)
    out_csv = SYSTEM_DIR / cfg["paths"]["e2e_csv"]
    tracks_dir = SYSTEM_DIR / cfg["paths"]["tracks_dir"]

    # WILDTRACK MOT GT
    wildtrack_cfg = cfg.get("datasets", {}).get("wildtrack")
    if args.ensure_wildtrack_mot:
        if wildtrack_cfg is None:
            logger.info("Brak sekcji datasets.wildtrack w configu — pomijam konwersję GT WILDTRACK.")
        else:
            mot_root = SYSTEM_DIR / wildtrack_cfg["mot_root"]
            if not mot_root.exists() or not any(mot_root.glob("WILDTRACK_*/gt/gt.txt")):
                logger.info("Konwersja WILDTRACK → MOT GT…")
                from reid_eval.wildtrack_to_mot import convert

                convert(SYSTEM_DIR / wildtrack_cfg["root"], mot_root)

    for combo in iter_combinations(cfg, smoke=args.smoke):
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        logger.info(
            "=== E2E START %s | %s | %s | %s ===",
            combo["dataset"],
            combo.get("seq_name"),
            combo["tracker"],
            combo["reid_extractor"],
        )
        try:
            result = run_tracking_combination(
                dataset=combo["dataset"],
                seq_name=combo.get("seq_name"),
                tracker=combo["tracker"],
                reid_key=combo["reid_extractor"],
                reid_bench=cfg,
                max_frames=args.max_frames if args.max_frames is not None else (30 if args.smoke else None),
                tracks_root=tracks_dir,
            )
            metrics: dict = {}
            fps = ""
            if result["status"] == "ok" and not args.skip_eval:
                metrics = eval_and_metrics(combo["dataset"], combo.get("seq_name"), result["tracker_folder"])
                # FPS: klatki / czas
                n_frames = 0
                if combo["dataset"] == "mot17" and combo.get("seq_name"):
                    from src.config import load_config

                    n_frames = count_sequence_frames(combo["seq_name"], load_config())
                    if args.max_frames:
                        n_frames = min(n_frames, args.max_frames)
                    elif args.smoke:
                        n_frames = min(n_frames, 30)
                if n_frames > 0 and result["elapsed_s"] > 0:
                    fps = f"{n_frames / result['elapsed_s']:.4f}"

            err = result.get("error") or metrics.get("_error", "")
            row = {
                "dataset": combo["dataset"],
                "sequence": combo.get("seq_name") or "WILDTRACK",
                "detector": combo["detector"],
                "tracker": combo["tracker"],
                "reid_extractor": combo["reid_extractor"],
                "hota": metrics.get("HOTA", metrics.get("HOTA(0)", "")),
                "mota": metrics.get("MOTA", ""),
                "idf1": metrics.get("IDF1", ""),
                "idsw": metrics.get("IDSW", metrics.get("IDs", "")),
                "fps": fps,
                "status": "error" if err and result["status"] != "ok" else result["status"],
                "error": err,
                "started": started,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            # HOTA key w TrackEval czasem 'HOTA'
            if row["hota"] == "" and "HOTA" in metrics:
                row["hota"] = metrics["HOTA"]
            append_row(out_csv, row)
            logger.info(
                "=== E2E DONE status=%s HOTA=%s IDF1=%s IDSW=%s ===",
                row["status"],
                row["hota"],
                row["idf1"],
                row["idsw"],
            )
        except Exception as exc:
            logger.exception("Kombinacja nieudana: %s", exc)
            append_row(
                out_csv,
                {
                    "dataset": combo["dataset"],
                    "sequence": combo.get("seq_name") or "WILDTRACK",
                    "detector": combo["detector"],
                    "tracker": combo["tracker"],
                    "reid_extractor": combo["reid_extractor"],
                    "status": "error",
                    "error": str(exc),
                    "started": started,
                    "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )

    logger.info("Wyniki E2E: %s", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
