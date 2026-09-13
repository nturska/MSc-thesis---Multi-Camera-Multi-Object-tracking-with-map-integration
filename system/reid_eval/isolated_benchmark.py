"""Etap 1: izolowany benchmark ekstrakcji cech Re-ID (Rank-1, mAP, latency)."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np

from reid_eval.crop_dataset import build_dataset_crops, load_crop_bgr, split_query_gallery
from reid_eval.feature_extraction import BaseReIDExtractor, build_extractor, load_reid_config
from reid_eval.metrics_reid import evaluate_rank_map

SYSTEM_DIR = Path(__file__).resolve().parents[1]

logger = logging.getLogger("isolated_benchmark")


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )


def embed_samples(extractor: BaseReIDExtractor, samples, batch_size: int = 32):
    feats = []
    ids = []
    cams = []
    keep = []
    crops_buf = []
    meta_buf = []
    for s in samples:
        crop = load_crop_bgr(s)
        if crop is None:
            continue
        crops_buf.append(crop)
        meta_buf.append(s)
        if len(crops_buf) >= batch_size:
            f = extractor.extract(crops_buf)
            for i, m in enumerate(meta_buf):
                if np.linalg.norm(f[i]) < 1e-12:
                    continue
                feats.append(f[i])
                ids.append(m.person_id)
                cams.append(m.camera_id)
                keep.append(m)
            crops_buf, meta_buf = [], []
    if crops_buf:
        f = extractor.extract(crops_buf)
        for i, m in enumerate(meta_buf):
            if np.linalg.norm(f[i]) < 1e-12:
                continue
            feats.append(f[i])
            ids.append(m.person_id)
            cams.append(m.camera_id)
            keep.append(m)
    if not feats:
        return np.zeros((0, extractor.embedding_dim), np.float32), np.array([]), np.array([]), []
    return np.stack(feats, 0), np.asarray(ids), np.asarray(cams), keep


def measure_latency(extractor: BaseReIDExtractor, crops, warmup: int, repeats: int | None = None) -> tuple[float, float]:
    """Zwraca (avg_ms_per_crop, throughput_crops_per_s)."""
    if not crops:
        return 0.0, 0.0
    extractor.warmup(warmup)
    n = repeats or min(len(crops), 64)
    subset = crops[:n]
    t0 = time.perf_counter()
    _ = extractor.extract(subset)
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / max(len(subset), 1)) * 1000.0
    fps = len(subset) / max(elapsed, 1e-9)
    return avg_ms, fps


def run_one(model_key: str, dataset: str, cfg: dict) -> dict:
    logger.info("=== START model=%s dataset=%s ===", model_key, dataset)
    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        unified = tuple(cfg.get("unified_input_size", [256, 128]))
        extractor = build_extractor(model_key, cfg, override_input_size=unified)
        samples = build_dataset_crops(cfg, dataset)
        cb = cfg.get("crop_benchmark", {})
        query, gallery = split_query_gallery(samples, query_ratio=float(cb.get("query_ratio", 0.3)), seed=int(cb.get("seed", 42)))

        emb_dir = SYSTEM_DIR / cfg["paths"]["embeddings_dir"] / model_key / dataset
        emb_dir.mkdir(parents=True, exist_ok=True)

        q_feats, q_ids, q_cams, q_keep = embed_samples(extractor, query, batch_size=int(cfg.get("batch_size", 32)))
        g_feats, g_ids, g_cams, g_keep = embed_samples(extractor, gallery, batch_size=int(cfg.get("batch_size", 32)))

        np.savez_compressed(
            emb_dir / "embeddings.npz",
            query_feats=q_feats,
            gallery_feats=g_feats,
            query_ids=q_ids,
            gallery_ids=g_ids,
            query_cams=q_cams,
            gallery_cams=g_cams,
        )
        (emb_dir / "manifest.txt").write_text(
            f"model={model_key}\ndataset={dataset}\nn_query={len(q_ids)}\nn_gallery={len(g_ids)}\n",
            encoding="utf-8",
        )

        metrics = evaluate_rank_map(
            q_feats,
            g_feats,
            q_ids,
            g_ids,
            q_cams if dataset == "wildtrack" else None,
            g_cams if dataset == "wildtrack" else None,
        )

        # latency na gallery crops
        lat_crops = []
        for s in g_keep[:64]:
            c = load_crop_bgr(s)
            if c is not None:
                lat_crops.append(c)
        avg_ms, thr = measure_latency(extractor, lat_crops, warmup=int(cfg.get("warmup_iters", 10)))

        row = {
            "model": model_key,
            "dataset": dataset,
            "rank1": f"{metrics['rank1']:.6f}",
            "map": f"{metrics['map']:.6f}",
            "avg_latency_ms": f"{avg_ms:.4f}",
            "throughput_fps": f"{thr:.4f}",
            "embedding_dim": extractor.embedding_dim,
            "status": "ok",
            "started": t_start,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        logger.info(
            "DONE %s/%s Rank-1=%.4f mAP=%.4f dim=%d latency=%.2fms",
            model_key,
            dataset,
            metrics["rank1"],
            metrics["map"],
            extractor.embedding_dim,
            avg_ms,
        )
        return row
    except Exception as exc:
        logger.exception("BŁĄD model=%s dataset=%s: %s", model_key, dataset, exc)
        return {
            "model": model_key,
            "dataset": dataset,
            "rank1": "",
            "map": "",
            "avg_latency_ms": "",
            "throughput_fps": "",
            "embedding_dim": "",
            "status": f"error: {exc}",
            "started": t_start,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Etap 1 — izolowany benchmark Re-ID")
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--datasets", nargs="*", default=None, choices=["mot17", "wildtrack"])
    args = parser.parse_args(argv)

    cfg = load_reid_config(args.config)
    log_path = SYSTEM_DIR / cfg["paths"]["log_file"]
    setup_logging(log_path)

    models = args.models or list(cfg.get("isolated_models", []))
    datasets = args.datasets or ["mot17", "wildtrack"]
    out_csv = SYSTEM_DIR / cfg["paths"]["isolated_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "model",
        "dataset",
        "rank1",
        "map",
        "avg_latency_ms",
        "throughput_fps",
        "embedding_dim",
        "status",
        "started",
        "finished",
    ]
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for model in models:
            for ds in datasets:
                row = run_one(model, ds, cfg)
                writer.writerow({k: row.get(k, "") for k in fields})
                f.flush()

    logger.info("Wyniki zapisane: %s", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
