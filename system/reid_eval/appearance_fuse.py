"""Wspólny appearance-gate (Deep OC-SORT / Hybrid-SORT) — min-fuse motion + embedding."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def embedding_distance(track_feats: np.ndarray, det_feats: np.ndarray) -> np.ndarray:
    """Cosine distance między L2-znormalizowanymi cechami. Shape: [n_trk, n_det]."""
    if track_feats is None or det_feats is None or len(track_feats) == 0 or len(det_feats) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    t = np.asarray(track_feats, dtype=np.float64)
    d = np.asarray(det_feats, dtype=np.float64)
    if t.ndim == 1:
        t = t.reshape(1, -1)
    if d.ndim == 1:
        d = d.reshape(1, -1)
    return np.maximum(0.0, cdist(t, d, metric="cosine")).astype(np.float32)


def fuse_appearance_into_iou(
    iou_matrix: np.ndarray,
    track_feats: np.ndarray | None,
    det_feats: np.ndarray | None,
    *,
    appearance_thresh: float = 0.25,
    proximity_thresh: float = 0.5,
) -> np.ndarray:
    """
    Jak Ultralytics Deep OC-SORT `_fuse_appearance`, ale startując od macierzy IoU (similarity):
      cost = 1 - iou
      emb = cosine/2 z gatingiem
      fused_cost = min(cost, emb)
      return 1 - fused_cost  (z powrotem similarity do maximizacji)
    """
    if track_feats is None or det_feats is None or iou_matrix.size == 0:
        return iou_matrix
    t = np.asarray(track_feats, dtype=np.float32)
    d = np.asarray(det_feats, dtype=np.float32)
    if t.size == 0 or d.size == 0 or t.shape[0] != iou_matrix.shape[1] or d.shape[0] != iou_matrix.shape[0]:
        # Hybrid association: iou_matrix is [n_det, n_trk]
        # embedding_distance returns [n_trk, n_det] — we transpose below
        pass

    n_det, n_trk = iou_matrix.shape
    if t.ndim == 1:
        t = t.reshape(1, -1)
    if d.ndim == 1:
        d = d.reshape(1, -1)
    if t.shape[0] != n_trk or d.shape[0] != n_det:
        return iou_matrix

    iou_dists = (1.0 - np.asarray(iou_matrix, dtype=np.float32)).clip(0.0, 1.0)
    emb = embedding_distance(t, d) / 2.0  # [n_trk, n_det]
    emb = emb.T  # [n_det, n_trk]
    emb = emb.copy()
    emb[emb > (1.0 - appearance_thresh)] = 1.0
    emb[iou_dists > (1.0 - proximity_thresh)] = 1.0
    fused = np.minimum(iou_dists, emb)
    return (1.0 - fused).astype(np.float32)


def smooth_feature(feat: np.ndarray | None, smooth: np.ndarray | None, alpha: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    """EMA + L2 (jak Ultralytics smooth_feature)."""
    if feat is None:
        return None, smooth
    feat = np.asarray(feat, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(feat))
    if norm < 1e-12:
        return None, smooth
    feat = feat / norm
    if smooth is None:
        return feat, feat.copy()
    smooth = alpha * np.asarray(smooth, dtype=np.float32).reshape(-1) + (1.0 - alpha) * feat
    sn = float(np.linalg.norm(smooth))
    if sn < 1e-12:
        return feat, feat.copy()
    smooth = smooth / sn
    return feat, smooth
