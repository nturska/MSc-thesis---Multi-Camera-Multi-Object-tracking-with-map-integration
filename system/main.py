"""
MCMT pipeline — Decoupled Detection and Tracking.

1) Ultralytics YOLO / RT-DETR: wyłącznie detekcja (`predict`, niski conf).
2) SCTTrackerAdapter: ramki detekcji → lokalny tracker SCT (`.update()`).
3) Zapis MOT Challenge z ID wybranymi przez `datasets.<ds>.output_ids`:
   `sct` — ID lokalnego trackera (jedna kamera, np. MOT17),
   `global` — Global ID z asocjacji trackletów między kamerami (np. WILDTRACK),
              tryb `mtmc.association`: none / reid / bev / reid_bev.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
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
from src.mtmc_association import MultiCameraAssociator
from src.pom_fusion import MotionMaskValidator, format_stats_log, iou_xyxy
from src.protocol import hardware_info
from trackers.adapter import SCTTrackerAdapter


def _reid_disabled(config) -> bool:
    reid_cfg = config.get("reid", {})
    extractor_key = reid_cfg.get("extractor") or reid_cfg.get("name")
    sct_name = config.get("sct_tracker", {}).get("name", "")
    return sct_name == "ByteTrack" or extractor_key == "none" or not bool(reid_cfg.get("enabled", True))


def _build_runtime_reid(config):
    """
    Buduje wspólny ekstraktor Re-ID dla SCT i asocjacji globalnej.
    Preferuje reid_eval.factory gdy `reid.extractor` jest ustawione;
    w przeciwnym razie legacy HF ViT (wsteczna kompatybilność).
    Zwraca (extractor, motion_only).
    """
    reid_cfg = config.get("reid", {})
    extractor_key = reid_cfg.get("extractor") or reid_cfg.get("name")

    # ByteTrack zawsze motion-only (baseline)
    if _reid_disabled(config):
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


def iter_frames(source: str, source_type: str = "opencv", max_frames: int | None = None, start_frame: int = 1):
    """Iterator (frame_idx, frame) — OpenCV pattern/wideo albo katalog obrazów (WILDTRACK).

    Numeracja klatek jest bezwzględna (od 1); klatki przed `start_frame` są pomijane,
    a `max_frames` to numer ostatniej klatki.
    """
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
            if frame_idx < start_frame:
                continue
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
        if frame_idx >= start_frame:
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
    """Czas przetwarzania klatek (bez ładowania modeli): odczyt, detekcja, MOG2, SCT, Re-ID + BEV."""
    tracker_name = config.get("experiment", {}).get("tracker_name", "MGR_Tracker")
    out_dir = Path("results") / tracker_name / "timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{video_name}_cam{camera_id}.json"
    path.write_text(json.dumps({**timing, "hardware": hardware_info()}, indent=2), encoding="utf-8")


# 1. PROCES POJEDYNCZEJ KAMERY
def camera_worker(camera_id, source, matrix_path, output_queue, worker_cfg, source_type="opencv", max_frames=None):
    try:
        _camera_loop(camera_id, source, matrix_path, output_queue, worker_cfg, source_type, max_frames)
    finally:
        output_queue.put({"camera_id": camera_id, "done": True})


def _camera_loop(camera_id, source, matrix_path, output_queue, worker_cfg, source_type, max_frames):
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
    # read_s (odczyt i dekodowanie klatki) nie wchodzi do czasu przetwarzania raportowanego w pracy.
    timing = {"frames": 0, "read_s": 0.0, "det_s": 0.0, "motion_s": 0.0, "sct_s": 0.0, "reid_s": 0.0}
    start_frame = int(worker_cfg.get("start_frame") or 1)

    try:
        t_read = time.perf_counter()
        for frame_idx, frame in iter_frames(source, source_type=source_type, max_frames=max_frames, start_frame=start_frame):
            # 1) Wyłącznie detekcja (niski próg conf — druga faza asocjacji ByteTrack/BoT-SORT)
            t0 = time.perf_counter()
            timing["read_s"] += t0 - t_read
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
                bx, by = float(point_bev[0][0][0]), float(point_bev[0][0][1])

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

                    frame_detections.append({
                        "bev": (bx, by),
                        "reid": None if reid_vector is None else np.asarray(reid_vector, dtype=np.float32).ravel(),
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

            if frame_detections or not sct_ids_only:
                output_queue.put({
                    "camera_id": camera_id,
                    "frame_idx": frame_idx,
                    "detections": frame_detections,
                })
            t_read = time.perf_counter()
        _write_timing(experiment_config, video_name, camera_id, timing)
    except FileNotFoundError as exc:
        print(f"[Kamera {camera_id}] BŁĄD: {exc}")
        return
    except Exception as exc:
        print(f"[Kamera {camera_id}] BŁĄD trackera/detekcji: {exc}")
        raise

    print(f"[Kamera {camera_id}] Zakończyła przetwarzanie.")



def build_associator(config) -> MultiCameraAssociator:
    """Asocjator globalny z sekcji `mtmc` (tryb + parametry); domyślnie Re-ID + BEV."""
    mtmc_cfg = config.get("mtmc", {})
    return MultiCameraAssociator(mtmc_cfg.get("association", "reid_bev"), **mtmc_cfg.get("params", {}))


def _drain(queue, processes, n_cameras):
    """Pakiety z kamer aż do sygnału końca każdej z nich; błąd, gdy proces padł bez sygnału."""
    done: set[int] = set()
    while len(done) < n_cameras:
        try:
            packet = queue.get(timeout=1.0)
        except Empty:
            dead = [p for p in processes if not p.is_alive() and p.exitcode not in (0, None)]
            if dead:
                raise RuntimeError(f"Proces kamery zakończył się kodem {dead[0].exitcode}")
            if not any(p.is_alive() for p in processes):
                break
            continue
        if packet.get("done"):
            done.add(packet["camera_id"])
            continue
        yield packet


def _synchronized_frames(packets, camera_ids):
    """Składa pakiety w pełne klatki (wszystkie kamery) w rosnącej kolejności numerów klatek."""
    pending: dict[int, list] = {}
    latest = {cid: 0 for cid in camera_ids}
    for packet in packets:
        latest[packet["camera_id"]] = packet["frame_idx"]
        pending.setdefault(packet["frame_idx"], []).extend(packet["detections"])
        ready_up_to = min(latest.values())
        for frame_idx in sorted(f for f in pending if f <= ready_up_to):
            yield frame_idx, pending.pop(frame_idx)
    for frame_idx in sorted(pending):
        yield frame_idx, pending.pop(frame_idx)


def run_sequence(config, run_info, start_method_set=True, max_frames=None):
    detection_cfg = config["detection"]
    sct_name = config.get("sct_tracker", {}).get("name", "BoT-SORT")
    mtmc_cfg = config.get("mtmc", {})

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

    associator = None
    if output_ids == "global":
        associator = build_associator(config)
        if associator.uses_reid and _reid_disabled(config):
            raise ValueError(f"Tryb asocjacji {associator.mode!r} wymaga cech Re-ID, a Re-ID jest wyłączone")
        print(f"ID w wynikach: Global ID (asocjacja trackletów, tryb {associator.mode})")
    else:
        print("ID w wynikach: lokalny tracker SCT")

    frame_range = mtmc_cfg.get("frame_range") or [1, max_frames]
    start_frame, end_frame = int(frame_range[0] or 1), frame_range[1]
    if max_frames is not None:
        end_frame = max_frames if end_frame is None else min(int(end_frame), max_frames)

    data_queue = mp.Queue()
    worker_cfg = {
        "detection": detection_cfg,
        "reid": config["reid"],
        "config": config,
        "sct_name": sct_name,
        "video_name": run_info["seq_name"],
        "output_ids": output_ids,
        "start_frame": start_frame,
        "reid_bundle": (None, False),  # budowane w camera_worker
    }

    if end_frame is not None:
        print(f"Zakres klatek: {start_frame}..{end_frame}")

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
                end_frame,
            ),
        )
        p.start()
        processes.append(p)

    tracker_name = run_info["tracker_name"]
    output_dir = Path("results") / tracker_name / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    if run_info["per_camera_results"]:
        out_paths = {cam["id"]: output_dir / f"{run_info['results_stem']}_{cam['name']}.txt" for cam in run_info["cameras"]}
    else:
        out_paths = {None: output_dir / f"{run_info['results_stem']}.txt"}
    print(f"Rozpoczęto śledzenie [{run_info['dataset']}/{run_info['seq_name']}]. Wyniki: {output_dir}")

    packets = _drain(data_queue, processes, len(processes))
    try:
        if output_ids == "sct":
            _write_sct_results(packets, out_paths[None])
        else:
            _write_global_results(packets, run_info, associator, out_paths, mtmc_cfg.get("dump_observations"))
    except KeyboardInterrupt:
        print("\nPrzerwanie przez użytkownika.")
    finally:
        for p in processes:
            p.terminate()
            p.join()
        print(f"Zakończono: {run_info['dataset']}/{run_info['seq_name']}.")


def _mot_line(frame_idx, track_id, box) -> str:
    x1, y1, x2, y2 = box
    return f"{frame_idx},{track_id},{x1},{y1},{x2 - x1},{y2 - y1},1,-1,-1,-1\n"


def _write_sct_results(packets, path) -> None:
    """Lokalne ID trackera → kolejne dodatnie liczby (format MOT wymaga ID >= 1)."""
    ids: dict[int, int] = {}
    with open(path, "w", encoding="utf-8") as out:
        for packet in packets:
            for det in packet["detections"]:
                gid = ids.setdefault(det["local_track_id"], len(ids) + 1)
                out.write(_mot_line(packet["frame_idx"], gid, det["box"]))


def _write_global_results(packets, run_info, associator, out_paths, dump_path) -> None:
    """
    Asocjacja klatka po klatce; wiersze zapisywane po zakończeniu, bo Global ID trackletu
    ustala się po `min_tracklet_frames` obserwacjach i obowiązuje też dla jego pierwszych klatek.
    """
    camera_ids = [cam["id"] for cam in run_info["cameras"]]
    rows = []
    stream = []
    for frame_idx, detections in _synchronized_frames(packets, camera_ids):
        observations = [
            {k: det[k] for k in ("camera_id", "local_track_id", "box", "bev", "reid", "motion_soft_penalty")}
            for det in detections
        ]
        if dump_path:
            stream.append({"frame_idx": frame_idx, "observations": observations})
        associator.update(frame_idx, observations)
        rows.extend((o["camera_id"], frame_idx, o["local_track_id"], o["box"]) for o in observations)
    associator.finalize()

    files = {cid: open(path, "w", encoding="utf-8") for cid, path in out_paths.items()}
    try:
        for camera_id, frame_idx, local_id, box in sorted(rows, key=lambda r: (r[0], r[1])):
            out = files.get(camera_id) or files[None]
            out.write(_mot_line(frame_idx, associator.global_id(camera_id, local_id), box))
    finally:
        for f in files.values():
            f.close()

    if dump_path:
        Path(dump_path).parent.mkdir(parents=True, exist_ok=True)
        with open(dump_path, "wb") as f:
            pickle.dump({"cameras": [{"id": c["id"], "name": c["name"]} for c in run_info["cameras"]], "frames": stream}, f)
        print(f"Zapisano strumień obserwacji: {dump_path} ({len(stream)} klatek)")


def apply_reid_override(config, reid: str | None) -> None:
    """
    Nadpisuje config['reid'] według CLI / ablacji.

    --reid none  → brak ekstraktora w SCT (asocjacja globalna musi wtedy działać w trybie
                   `none` albo `bev`).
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
