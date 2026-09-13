"""Metryki izolowanego Re-ID: Rank-1, mAP (CMC / average precision)."""

from __future__ import annotations

import numpy as np


def cosine_distance_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Odległość cosinusowa = 1 - similarity; wektory powinny być L2-norm."""
    q = np.nan_to_num(np.asarray(query, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.nan_to_num(np.asarray(gallery, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # L2 ponownie (bezpieczeństwo)
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    gn = np.linalg.norm(g, axis=1, keepdims=True)
    q = q / np.maximum(qn, 1e-12)
    g = g / np.maximum(gn, 1e-12)
    sim = np.clip(q @ g.T, -1.0, 1.0)
    return (1.0 - sim).astype(np.float32)


def evaluate_rank_map(
    query_feats: np.ndarray,
    gallery_feats: np.ndarray,
    query_ids: np.ndarray,
    gallery_ids: np.ndarray,
    query_cams: np.ndarray | None = None,
    gallery_cams: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Standardowa ewaluacja person Re-ID (single-gallery-shot AP + CMC).
    Opcjonalnie usuwa z gallery próbki tej samej tożsamości i kamery (cross-camera).
    """
    qf = np.asarray(query_feats, dtype=np.float32)
    gf = np.asarray(gallery_feats, dtype=np.float32)
    q_ids = np.asarray(query_ids)
    g_ids = np.asarray(gallery_ids)
    if qf.ndim != 2 or gf.ndim != 2 or qf.shape[0] == 0 or gf.shape[0] == 0:
        return {"rank1": 0.0, "map": 0.0}

    dist = cosine_distance_matrix(qf, gf)
    aps: list[float] = []
    cmc = np.zeros(gf.shape[0], dtype=np.float64)

    for i in range(qf.shape[0]):
        distances = dist[i].copy()
        mask = np.ones(gf.shape[0], dtype=bool)
        # usuń tę samą kamerę + ID (protokół Market/MOT cross-view gdy dostępne)
        if query_cams is not None and gallery_cams is not None:
            same = (g_ids == q_ids[i]) & (gallery_cams == query_cams[i])
            mask &= ~same
        # zawsze usuń dokładny duplikat indeksu jeśli gallery==query shared
        order = np.argsort(distances)
        order = order[mask[order]]
        if order.size == 0:
            continue
        matches = (g_ids[order] == q_ids[i]).astype(np.float64)
        if matches.sum() == 0:
            continue
        # CMC
        rank_idx = int(np.where(matches == 1)[0][0])
        cmc[rank_idx:] += 1.0
        # AP
        tmp_cmc = matches.cumsum()
        precision = tmp_cmc / (np.arange(len(matches)) + 1.0)
        aps.append(float((precision * matches).sum() / matches.sum()))

    n_valid = max(len(aps), 1)
    if len(aps) == 0:
        return {"rank1": 0.0, "map": 0.0}
    cmc /= float(len(aps))
    return {"rank1": float(cmc[0]), "map": float(np.mean(aps))}
