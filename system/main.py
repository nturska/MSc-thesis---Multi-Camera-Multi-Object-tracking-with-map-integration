"""
MCMT pipeline — Decoupled Detection and Tracking.

1) Ultralytics YOLO / RT-DETR: wyłącznie detekcja (`predict`, niski conf).
2) SCTTrackerAdapter: ramki detekcji → lokalny tracker SCT (`.update()`).
3) Zapis MOT Challenge z ID wybranymi przez `datasets.<ds>.output_ids`:
   `sct` — ID lokalnego trackera (jedna kamera, np. MOT17),
   `global` — ID z GlobalTracker (Re-ID + BEV, wiele kamer, np. WILDTRACK).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import multiprocessing as mp
from queue import Empty
from ultralytics import YOLO, RTDETR

from src.config import load_config, resolve_detector_weights, resolve_run, list_sequences
from src.device import get_torch_device
from src.reid_extractor import ReIDExtractor
from src.global_tracker import GlobalTracker
from src.pom_fusion import MotionMaskValidator, format_stats_log, iou_xyxy
from trackers.adapter import SCTTrackerAdapter


def _build_runtime_reid(config):
    """
    Buduje wspólny ekstraktor Re-ID dla SCT + GlobalTracker.
    Preferuje reid_eval.factory gdy `reid.extractor` jest ustawione;
    w przeciwnym razie legacy HF ViT (wsteczna kompatybilność).
    Zwraca (extractor, motion_only).
    """
    reid_cfg = config.get("reid", {})
    sct_name = config.get("sct_tracker", {}).get("name", "")
    extractor_key = reid_cfg.get("extractor") or reid_cfg.get("name")
    enabled = bool(reid_cfg.get("enabled", True))

    # ByteTrack zawsze motion-only (baseline)
    if sct_name == "ByteTrack" or extractor_key == "none" or not enabled:
        from reid_eval.feature_extraction import NoneExtractor

        return NoneExtractor(min_crop_size=int(reid_cfg.get("min_crop_size", 10))), True

    if extractor_key in (None, "", "vit_legacy"):
        return (
            ReIDExtractor(
                model_name=reid_cfg.get("model_name", "google/vit-base-patch16-224-in21k"),
                min_crop_size=int(reid_cfg.get("min_crop_size", 10)),
            ),
            False,
        )

    from reid_eval.feature_extraction import build_extractor, load_reid_config

    bench = load_reid_config(reid_cfg.get("benchmark_config"))
    if "appearance" in config:
        bench.setdefault("appearance", {}).update(config["appearance"])
    return build_extractor(str(extractor_key), bench), False


class _LegacyReIDAdapter:
    """Dopasowuje stary ReIDExtractor do API extract_from_frame / extract."""

    def __init__(self, inner: ReIDExtractor):
        self.inner = inner
        self.name = "vit_legacy"
        self.embedding_dim = 768
        self.min_crop_size = inner.min_crop_size

    def extract_from_frame(self, frame, box):
        return self.inner.extract_features(frame, box)

    def extract(self, crops):
        import numpy as np

        return np.zeros((len(crops), self.embedding_dim), dtype=np.float32)



def load_detector(model_name: str, device):
    """Ładuje YOLO lub RT-DETR na podstawie nazwy wag."""
    resolved = resolve_detector_weights(model_name)

    if "rtdetr" in resolved.lower() or "rt-detr" in resolved.lower():
        model = RTDETR(resolved)
    else:
        model = YOLO(resolved)
    model.to(device)
    return model


def iter_frames(source: str, source_type: str = "opencv", max_frames: int | None = None):
    """Iterator (frame_idx, frame) — OpenCV pattern/wideo albo katalog obrazów (WILDTRACK)."""
    if source_type == "image_dir":
        if not os.path.isdir(source):
            raise FileNotFoundError(f"Brak katalogu obrazów: {source}")
        files = sorted(
            f for f in os.listdir(source)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        )
        if not files:
            raise FileNotFoundError(f"Brak obrazów w: {source}")
        for frame_idx, name in enumerate(files, start=1):
            if max_frames is not None and frame_idx > max_frames:
                break
            frame = cv2.imread(os.path.join(source, name))
            if frame is None:
                continue
            yield frame_idx, frame
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie można otworzyć źródła wideo: {source}")
    frame_idx = 1
    while True:
        if max_frames is not None and frame_idx > max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break
        yield frame_idx, frame
        frame_idx += 1
    cap.release()


def _boxes_to_numpy(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wyciąga xyxy / conf / cls z wyniku Ultralytics predict (puste tablice, gdy brak detekcji)."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
    conf = boxes.conf.cpu().numpy().astype(np.float32)
    cls = boxes.cls.cpu().numpy().astype(np.float32)
    return xyxy, conf, cls


def _write_timing(config, video_name, camera_id, timing) -> None:
    """Czas przetwarzania klatek (bez ładowania modeli): detekcja, MOG2, SCT, Re-ID + BEV."""
    tracker_name = config.get("experiment", {}).get("tracker_name", "MGR_Tracker")
    out_dir = Path("results") / tracker_name / "timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{video_name}_cam{camera_id}.json"
    path.write_text(json.dumps(timing, indent=2), encoding="utf-8")


# 1. PROCES POJEDYNCZEJ KAMERY
def camera_worker(camera_id, source, matrix_path, output_queue, worker_cfg, source_type="opencv", max_frames=None):
    device = get_torch_device()
    print(f"[Kamera {camera_id}] Urządzenie: {device}")
    detection_cfg = worker_cfg["detection"]
    reid_cfg = worker_cfg["reid"]
    experiment_config = worker_cfg["config"]
    sct_name = worker_cfg["sct_name"]
    video_name = worker_cfg.get("video_name")
    sct_ids_only = worker_cfg.get("output_ids") == "sct"

    model = load_detector(detection_cfg["model"], device)
    reid_extractor, motion_only = worker_cfg.get("reid_bundle", (None, False))
    if reid_extractor is None:
        reid_extractor, motion_only = _build_runtime_reid(experiment_config)
        if isinstance(reid_extractor, ReIDExtractor):
            reid_extractor = _LegacyReIDAdapter(reid_extractor)
    # Uniwersalny adapter SCT — ten sam obiekt ekstraktora (zawężone B)
    sct_tracker = SCTTrackerAdapter(
        experiment_config,
        tracker_name=sct_name,
        device=device,
        video_name=video_name,
        reid_extractor=None if motion_only else reid_extractor,
    )

    motion_cfg = experiment_config.get("motion_validation", {})
    motion_validator = MotionMaskValidator(motion_cfg) if motion_cfg.get("enabled", True) else None
    if motion_validator is not None and motion_validator.enabled:
        print(
            f"[Kamera {camera_id}] Motion-mask validation (MOG2) WŁĄCZONA "
            f"(warmup={motion_validator.cfg.get('warmup_frames')})"
        )
    tracks_from_previous_frame: list = []

    if not os.path.exists(matrix_path):
        print(f"[Kamera {camera_id}] BŁĄD: Brak macierzy {matrix_path}")
        return
    H = np.load(matrix_path)
    timing = {"frames": 0, "det_s": 0.0, "motion_s": 0.0, "sct_s": 0.0, "reid_s": 0.0}

    try:
        for frame_idx, frame in iter_frames(source, source_type=source_type, max_frames=max_frames):
            # 1) Wyłącznie detekcja (niski próg conf — druga faza asocjacji ByteTrack/BoT-SORT)
            t0 = time.perf_counter()
            results = model.predict(
                frame,
                device=device,
                verbose=False,
                classes=detection_cfg["classes"],
                conf=detection_cfg["conf"],
                iou=detection_cfg["iou"],
            )
            xyxy, conf, cls = _boxes_to_numpy(results[0])
            t1 = time.perf_counter()

            # 1b) Heurystyczna walidacja YOLO vs maska MOG2 (przed SCT)
            motion_meta_by_box: dict[tuple, dict] = {}
            if motion_validator is not None and motion_validator.enabled:
                xyxy, conf, cls, motion_meta, mv_stats = motion_validator.validate_detections(
                    frame, xyxy, conf, cls, tracks_from_previous_frame=tracks_from_previous_frame
                )
                for box, m in zip(xyxy, motion_meta):
                    key = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    motion_meta_by_box[key] = m
                if frame_idx == 1 or frame_idx % 30 == 0 or mv_stats.n_rejected > 0:
                    print(format_stats_log(camera_id, frame_idx, mv_stats, n_tracks=len(tracks_from_previous_frame)))

            # 2) Lokalny tracker SCT
            t2 = time.perf_counter()
            tracks = sct_tracker.update(xyxy, conf, cls, frame)
            tracks_from_previous_frame = list(tracks)
            t3 = time.perf_counter()

            frame_detections = []
            for trk in tracks:
                x1, y1, x2, y2 = trk["box"]
                x1_i, y1_i, x2_i, y2_i = map(int, (x1, y1, x2, y2))
                if sct_ids_only:
                    frame_detections.append({
                        "box": (x1_i, y1_i, x2_i, y2_i),
                        "camera_id": camera_id,
                        "local_track_id": trk["track_id"],
                    })
                    continue

                u, v = int((x1 + x2) / 2), int(y2)
                point_camera = np.array([[[u, v]]], dtype=np.float32)
                point_bev = cv2.perspectiveTransform(point_camera, H)
                bx, by = int(point_bev[0][0][0]), int(point_bev[0][0][1])

                # Najbliższa meta walidacji (IoU z przefiltrowanymi detekcjami)
                motion_info = {
                    "foreground_ratio": None,
                    "bottom_ratio": None,
                    "symmetric_difference_ratio": None,
                    "motion_status": "n/a",
                    "validated": True,
                    "soft_penalty_confidence": 0.0,
                    "soft_penalty_global": 0.0,
                }
                if motion_meta_by_box:
                    best_iou = -1.0
                    best_meta = None
                    for (mx1, my1, mx2, my2), m in motion_meta_by_box.items():
                        iou = iou_xyxy((x1, y1, x2, y2), (mx1, my1, mx2, my2))
                        if iou > best_iou:
                            best_iou = iou
                            best_meta = m
                    if best_meta is not None and best_iou >= 0.1:
                        motion_info = best_meta

                # Kara globalna (osobna od korekty conf przed SCT)
                global_pen = float(motion_info.get("soft_penalty_global") or 0.0)

                if motion_only:
                    frame_detections.append({
                        "bev": (bx, by),
                        "reid": None,
                        "box": (x1_i, y1_i, x2_i, y2_i),
                        "camera_id": camera_id,
                        "local_track_id": trk["track_id"],
                        "motion": motion_info,
                        "motion_soft_penalty": global_pen,
                    })
                else:
                    if hasattr(reid_extractor, "extract_from_frame"):
                        reid_vector = reid_extractor.extract_from_frame(
                            frame, np.array([x1, y1, x2, y2], dtype=np.float32)
                        )
                    else:
                        reid_vector = reid_extractor.extract_features(
                            frame, np.array([x1, y1, x2, y2], dtype=np.float32)
                        )

                    if reid_vector is not None:
                        frame_detections.append({
                            "bev": (bx, by),
                            "reid": reid_vector,
                            "box": (x1_i, y1_i, x2_i, y2_i),
                            "camera_id": camera_id,
                            "local_track_id": trk["track_id"],
                            "motion": motion_info,
                            "motion_soft_penalty": global_pen,
                        })

            t4 = time.perf_counter()
            timing["frames"] += 1
            timing["det_s"] += t1 - t0
            timing["motion_s"] += t2 - t1
            timing["sct_s"] += t3 - t2
            timing["reid_s"] += t4 - t3

            if frame_detections:
                output_queue.put({
                    "camera_id": camera_id,
                    "frame_idx": frame_idx,
                    "detections": frame_detections,
                })
        _write_timing(experiment_config, video_name, camera_id, timing)
    except FileNotFoundError as exc:
        print(f"[Kamera {camera_id}] BŁĄD: {exc}")
        return
    except Exception as exc:
        print(f"[Kamera {camera_id}] BŁĄD trackera/detekcji: {exc}")
        raise

    print(f"[Kamera {camera_id}] Zakończyła przetwarzanie.")



def run_sequence(config, run_info, start_method_set=True, max_frames=None):
    detection_cfg = config["detection"]
    global_cfg = config["global_tracker"]
    sct_name = config.get("sct_tracker", {}).get("name", "BoT-SORT")

    if not start_method_set:
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass

    output_ids = config.get("datasets", {}).get(run_info["dataset"], {}).get("output_ids", "global")
    if output_ids not in ("sct", "global"):
        raise ValueError(f"datasets.{run_info['dataset']}.output_ids musi być 'sct' albo 'global', jest {output_ids!r}")
    if output_ids == "sct" and len(run_info["cameras"]) != 1:
        raise ValueError("output_ids='sct' wymaga jednej kamery; dla wielu kamer użyj 'global'")
    print(f"ID w wynikach: {output_ids} ({'lokalny tracker SCT' if output_ids == 'sct' else 'GlobalTracker'})")

    data_queue = mp.Queue()
    global_tracker = GlobalTracker(
        max_visual_cost=global_cfg["max_visual_cost"],
        max_spatial_dist=global_cfg["max_spatial_dist"],
        max_missed_frames=global_cfg["max_missed_frames"],
        motion_only=bool(config.get("reid", {}).get("extractor") == "none"
                         or not config.get("reid", {}).get("enabled", True)
                         or sct_name == "ByteTrack"),
    )

    # Jeden ekstraktor na cały run — tworzony w parent i przekazywany do workerów (spawn pickle)
    # Przy multiprocessing spawn model ładujemy w workerze (bezpieczniej dla CUDA/MPS).
    worker_cfg = {
        "detection": detection_cfg,
        "reid": config["reid"],
        "config": config,
        "sct_name": sct_name,
        "video_name": run_info["seq_name"],
        "output_ids": output_ids,
        "reid_bundle": (None, False),  # budowane w camera_worker
    }

    if max_frames is not None:
        print(f"SMOKE / limit: przetwarzam tylko pierwsze {max_frames} klatek.")

    print(f"SCT tracker: {sct_name} | detektor: {detection_cfg['model']} | conf={detection_cfg['conf']}")

    processes = []
    for cam in run_info["cameras"]:
        p = mp.Process(
            target=camera_worker,
            args=(
                cam["id"],
                cam["source"],
                cam["matrix"],
                data_queue,
                worker_cfg,
                cam.get("source_type", "opencv"),
                max_frames,
            ),
        )
        p.start()
        processes.append(p)

    tracker_name = run_info["tracker_name"]
    output_dir = Path("results") / tracker_name / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_files = {}
    if run_info["per_camera_results"]:
        for cam in run_info["cameras"]:
            path = output_dir / f"{run_info['results_stem']}_{cam['name']}.txt"
            results_files[cam["id"]] = open(path, "w", encoding="utf-8")
            print(f"Wyniki kamery {cam['name']}: {path}")
    else:
        path = output_dir / f"{run_info['results_stem']}.txt"
        results_files[None] = open(path, "w", encoding="utf-8")
        print(f"Rozpoczęto śledzenie [{run_info['dataset']}/{run_info['seq_name']}]. Wyniki: {path}")

    # Lokalne ID trackera → kolejne dodatnie liczby (format MOT wymaga ID >= 1)
    sct_output_ids: dict[int, int] = {}
    try:
        while True:
            try:
                packet = data_queue.get(timeout=1.0)
            except Empty:
                if not any(p.is_alive() for p in processes):
                    break
                continue

            frame_idx = packet["frame_idx"]
            camera_id = packet["camera_id"]
            detections = packet["detections"]

            if output_ids == "sct":
                matched_targets = detections
                for det in detections:
                    det["global_id"] = sct_output_ids.setdefault(det["local_track_id"], len(sct_output_ids) + 1)
            else:
                matched_targets = global_tracker.update(detections)

            out_file = results_files.get(camera_id) or results_files.get(None)
            for target in matched_targets:
                x1, y1, x2, y2 = target["box"]
                g_id = target["global_id"]
                width = x2 - x1
                height = y2 - y1
                # Format MOT Challenge (bez zmian)
                out_file.write(f"{frame_idx},{g_id},{x1},{y1},{width},{height},1,-1,-1,-1\n")

    except KeyboardInterrupt:
        print("\nPrzerwanie przez użytkownika.")

    finally:
        for p in processes:
            p.terminate()
            p.join()
        for f in results_files.values():
            f.close()
        print(f"Zakończono: {run_info['dataset']}/{run_info['seq_name']}.")


def apply_reid_override(config, reid: str | None) -> None:
    """
    Nadpisuje config['reid'] według CLI / ablacji.

    --reid none  → motion-only: brak ekstraktora SCT, GlobalTracker.motion_only=True
                   (koszt wizualny / macierz Re-ID całkowicie pomijane).
    --reid osnet → włącza OSNet (oraz appearance-gate w Hybrid-SORT / Deep OC-SORT).
    """
    if reid is None:
        return
    key = str(reid).strip().lower()
    config.setdefault("reid", {})
    config["reid"]["enabled"] = True
    config["reid"]["extractor"] = key
    if key == "none":
        # Jawne wyłączenie wyglądu — reszta hiperparametrów trackera bez zmian.
        return
    config["reid"].setdefault("benchmark_config", "configs/reid_benchmark.yaml")


def main(
    config_path=None,
    dataset=None,
    seq_name=None,
    run_all=None,
    max_frames=None,
    reid=None,
):
    config = load_config(config_path)
    experiment_cfg = config["experiment"]

    if dataset is not None:
        experiment_cfg["dataset"] = dataset
    if seq_name is not None:
        experiment_cfg["seq_name"] = seq_name
    if run_all is None:
        run_all = bool(experiment_cfg.get("run_all_sequences", False))

    apply_reid_override(config, reid)

    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass

    dataset_name = experiment_cfg["dataset"].lower()
    if run_all:
        sequences = list_sequences(config, dataset_name)
    else:
        run = resolve_run(config, dataset=dataset_name, seq_name=experiment_cfg.get("seq_name"))
        sequences = [run["seq_name"]]

    sct_name = config.get("sct_tracker", {}).get("name", "BoT-SORT")
    reid_key = config.get("reid", {}).get("extractor", "?")
    motion_only = (
        reid_key == "none"
        or not config.get("reid", {}).get("enabled", True)
        or sct_name == "ByteTrack"
    )
    print(
        f"Dataset: {dataset_name} | sekwencje: {sequences} | SCT: {sct_name} | "
        f"Re-ID: {reid_key} | motion_only={motion_only}"
    )

    for seq in sequences:
        run_info = resolve_run(config, dataset=dataset_name, seq_name=seq)
        run_sequence(
            config,
            run_info,
            start_method_set=True,
            max_frames=max_frames,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCMT pipeline — MOT17 / WILDTRACK (decoupled det+track)")
    parser.add_argument("--config", default=None, help="Ścieżka do experiment.yaml")
    parser.add_argument("--dataset", choices=["mot17", "wildtrack"], default=None)
    parser.add_argument("--seq", dest="seq_name", default=None, help="Nazwa sekwencji (np. MOT17-02-FRCNN)")
    parser.add_argument("--all", dest="run_all", action="store_true", help="Wszystkie sekwencje zbioru")
    parser.add_argument(
        "--reid",
        default=None,
        choices=["none", "osnet", "fastreid", "transreid", "personvit", "vit_legacy"],
        help="Ekstraktor Re-ID: 'none' = motion-only (bez kosztu wizualnego), 'osnet' = OSNet",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit klatek (np. 30 do smoke testu); domyślnie cała sekwencja",
    )
    args = parser.parse_args()
    main(
        config_path=args.config,
        dataset=args.dataset,
        seq_name=args.seq_name,
        run_all=args.run_all if args.run_all else None,
        max_frames=args.max_frames,
        reid=args.reid,
    )
