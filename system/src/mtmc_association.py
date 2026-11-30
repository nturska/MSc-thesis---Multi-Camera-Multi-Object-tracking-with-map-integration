"""
Asocjacja globalna (MTMC): tracklety SCT z wielu kamer → wspólne Global ID.

Jednostką asocjacji jest tracklet, czyli para (kamera, lokalne ID trackera SCT). Raz
przypisany tracklet zachowuje Global ID do końca; decyzja zapada, gdy tracklet ma
`min_tracklet_frames` obserwacji albo gdy zniknie wcześniej. Klatki są przetwarzane
po kolei, a kamery w ustalonej kolejności, więc wynik jest deterministyczny.

Tryby (ablacja):
    none      — bez asocjacji: każdy tracklet dostaje nowe Global ID,
    reid      — koszt: odległość kosinusowa cech wyglądu, bramka max_visual_cost,
    bev       — koszt: odległość na planie terenu, bramka max_spatial_dist (+ ruch),
    reid_bev  — koszt wyglądu, dopuszczalne tylko pary spełniające obie bramki.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

MODES = ("none", "reid", "bev", "reid_bev")
_INF = 1e6


@dataclass
class _Identity:
    feature: np.ndarray | None
    position: tuple[float, float]
    last_frame: int
    camera_last_frame: dict[int, int] = field(default_factory=dict)


@dataclass
class _Tracklet:
    camera_id: int
    first_frame: int
    last_frame: int
    position: tuple[float, float]
    n_obs: int = 0
    feature_sum: np.ndarray | None = None
    penalty_sum: float = 0.0
    global_id: int | None = None

    def add(self, obs: dict[str, Any], frame_idx: int) -> None:
        self.n_obs += 1
        self.last_frame = frame_idx
        self.position = tuple(obs["bev"])
        self.penalty_sum += float(obs.get("motion_soft_penalty") or 0.0)
        feat = _normalized(obs.get("reid"))
        if feat is not None:
            self.feature_sum = feat if self.feature_sum is None else self.feature_sum + feat

    @property
    def feature(self) -> np.ndarray | None:
        return _normalized(self.feature_sum)

    @property
    def penalty(self) -> float:
        return self.penalty_sum / self.n_obs if self.n_obs else 0.0


def _normalized(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    v = np.asarray(vec, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


class MultiCameraAssociator:
    def __init__(
        self,
        mode: str = "reid_bev",
        *,
        max_visual_cost: float = 0.4,
        max_spatial_dist: float = 100.0,
        max_speed: float = 200.0,
        fps: float = 2.0,
        max_missed_frames: int = 20,
        min_tracklet_frames: int = 3,
        feature_momentum: float = 0.9,
        use_motion_penalty: bool = False,
        record_events: bool = False,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"Nieznany tryb asocjacji {mode!r}; dostępne: {MODES}")
        self.mode = mode
        self.max_visual_cost = float(max_visual_cost)
        self.max_spatial_dist = float(max_spatial_dist)
        self.max_speed = float(max_speed)
        self.fps = float(fps)
        self.max_missed_frames = int(max_missed_frames)
        self.min_tracklet_frames = int(min_tracklet_frames)
        self.feature_momentum = float(feature_momentum)
        self.use_motion_penalty = bool(use_motion_penalty)
        self.record_events = bool(record_events)
        self.events: list[dict[str, Any]] = []
        self._identities: dict[int, _Identity] = {}
        self._tracklets: dict[tuple[int, int], _Tracklet] = {}
        self._next_id = 1

    @property
    def uses_reid(self) -> bool:
        return self.mode in ("reid", "reid_bev")

    @property
    def uses_bev(self) -> bool:
        return self.mode in ("bev", "reid_bev")

    def update(self, frame_idx: int, observations: list[dict[str, Any]]) -> None:
        """Obserwacje jednej klatki ze wszystkich kamer: camera_id, local_track_id, bev, reid."""
        seen: set[tuple[int, int]] = set()
        positions: dict[int, list[tuple[float, float]]] = {}
        occupied: set[tuple[int, int]] = set()
        for obs in sorted(observations, key=lambda o: (o["camera_id"], o["local_track_id"])):
            key = (int(obs["camera_id"]), int(obs["local_track_id"]))
            tracklet = self._tracklets.get(key)
            if tracklet is None:
                tracklet = _Tracklet(key[0], frame_idx, frame_idx, tuple(obs["bev"]))
                self._tracklets[key] = tracklet
            tracklet.add(obs, frame_idx)
            seen.add(key)
            if tracklet.global_id is not None:
                # Wznowiony tor SCT może nachodzić na inny tracklet tej samej osoby w tej kamerze;
                # jedna osoba nie może mieć dwóch ramek w jednej klatce jednej kamery.
                if (tracklet.global_id, tracklet.camera_id) in occupied:
                    self._assign(tracklet, None)
                occupied.add((tracklet.global_id, tracklet.camera_id))
                self._observe(tracklet, obs, frame_idx, positions)

        for gid, pts in positions.items():
            ident = self._identities.get(gid)
            if ident is not None:
                ident.position = tuple(np.mean(np.asarray(pts), axis=0))

        ready = [
            key for key, t in self._tracklets.items()
            if t.global_id is None and (t.n_obs >= self.min_tracklet_frames or key not in seen)
        ]
        self._resolve(sorted(ready), frame_idx)
        self._expire(frame_idx)

    def finalize(self) -> None:
        """Rozstrzyga tracklety, które do końca nie osiągnęły min_tracklet_frames."""
        pending = sorted(k for k, t in self._tracklets.items() if t.global_id is None)
        if pending:
            last = max(self._tracklets[k].last_frame for k in pending)
            self._resolve(pending, last)

    def global_id(self, camera_id: int, local_track_id: int) -> int | None:
        tracklet = self._tracklets.get((int(camera_id), int(local_track_id)))
        return None if tracklet is None else tracklet.global_id

    def _observe(self, tracklet: _Tracklet, obs: dict[str, Any], frame_idx: int, positions: dict) -> None:
        ident = self._identities.get(tracklet.global_id)
        if ident is None:
            ident = _Identity(None, tuple(obs["bev"]), frame_idx)
            self._identities[tracklet.global_id] = ident
        ident.last_frame = frame_idx
        ident.camera_last_frame[tracklet.camera_id] = frame_idx
        positions.setdefault(tracklet.global_id, []).append(tuple(obs["bev"]))
        self._blend_feature(ident, _normalized(obs.get("reid")))

    def _blend_feature(self, ident: _Identity, feat: np.ndarray | None) -> None:
        if feat is None:
            return
        if ident.feature is None:
            ident.feature = feat
            return
        ident.feature = _normalized(self.feature_momentum * ident.feature + (1.0 - self.feature_momentum) * feat)

    def _expire(self, frame_idx: int) -> None:
        stale = [gid for gid, i in self._identities.items() if frame_idx - i.last_frame > self.max_missed_frames]
        for gid in stale:
            del self._identities[gid]

    def _cost(self, tracklet: _Tracklet, ident: _Identity) -> float:
        if ident.camera_last_frame.get(tracklet.camera_id, -_INF) >= tracklet.first_frame:
            return _INF
        visual = None
        if self.uses_reid:
            feat = tracklet.feature
            if feat is None or ident.feature is None:
                return _INF
            visual = 1.0 - float(np.dot(feat, ident.feature))
            if self.use_motion_penalty:
                visual = min(1.0, visual + tracklet.penalty)
            if visual > self.max_visual_cost:
                return _INF
        if self.uses_bev:
            _, dist, gate = self._spatial_terms(tracklet, ident)
            if dist > gate:
                return _INF
            if visual is None:
                return dist / gate
        return visual

    def _spatial_terms(self, tracklet: _Tracklet, ident: _Identity) -> tuple[float, float, float]:
        """(przerwa [s], odległość na planie [cm], szerokość bramki d_max + v_max·Δt [cm])."""
        gap_s = abs(tracklet.last_frame - ident.last_frame) / self.fps
        gate = self.max_spatial_dist + self.max_speed * gap_s
        dist = float(np.hypot(tracklet.position[0] - ident.position[0], tracklet.position[1] - ident.position[1]))
        return gap_s, dist, gate

    def _event(self, frame_idx: int, key: tuple[int, int], gid: int | None, cost: float | None) -> dict[str, Any]:
        tracklet = self._tracklets[key]
        event: dict[str, Any] = {
            "frame_idx": frame_idx,
            "camera_id": key[0],
            "local_track_id": key[1],
            "tracklet_frames": tracklet.n_obs,
            "matched": gid is not None,
            "global_id": gid,
            "cost": cost,
        }
        if gid is not None:
            ident = self._identities[gid]
            gap_s, dist, gate = self._spatial_terms(tracklet, ident)
            other_cams = [c for c, f in ident.camera_last_frame.items() if c != key[0] and f >= tracklet.first_frame]
            event.update({
                "gap_s": gap_s,
                "dist_cm": dist,
                "gate_cm": gate,
                "simultaneous": bool(other_cams),
                "cameras_seen": sorted(ident.camera_last_frame),
            })
        return event

    def _resolve(self, keys: list[tuple[int, int]], frame_idx: int) -> None:
        by_camera: dict[int, list[tuple[int, int]]] = {}
        for key in keys:
            by_camera.setdefault(key[0], []).append(key)
        for camera_id in sorted(by_camera):
            batch = by_camera[camera_id]
            matches: dict[tuple[int, int], int] = {}
            match_cost: dict[tuple[int, int], float] = {}
            candidates = [
                gid for gid, i in self._identities.items()
                if frame_idx - i.last_frame <= self.max_missed_frames
            ] if self.mode != "none" else []
            if candidates:
                cost = np.array([[self._cost(self._tracklets[k], self._identities[g]) for g in candidates] for k in batch])
                rows, cols = linear_sum_assignment(cost)
                for r, c in zip(rows, cols):
                    if cost[r, c] < _INF:
                        matches[batch[r]] = candidates[c]
                        match_cost[batch[r]] = float(cost[r, c])
            if self.record_events:
                # Przed _assign: stan tożsamości taki, jaki widział koszt dopasowania.
                self.events.extend(self._event(frame_idx, k, matches.get(k), match_cost.get(k)) for k in batch)
            for key in batch:
                self._assign(self._tracklets[key], matches.get(key))

    def _assign(self, tracklet: _Tracklet, gid: int | None) -> None:
        if gid is None:
            gid = self._next_id
            self._next_id += 1
            self._identities[gid] = _Identity(tracklet.feature, tracklet.position, tracklet.last_frame)
        else:
            ident = self._identities[gid]
            self._blend_feature(ident, tracklet.feature)
            if tracklet.last_frame >= ident.last_frame:
                ident.position = tracklet.position
                ident.last_frame = tracklet.last_frame
        ident = self._identities[gid]
        ident.camera_last_frame[tracklet.camera_id] = max(
            ident.camera_last_frame.get(tracklet.camera_id, -1), tracklet.last_frame
        )
        tracklet.global_id = gid


def associate_stream(
    frames: list[dict[str, Any]],
    mode: str,
    params: dict[str, Any],
    *,
    roi: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> list[tuple[int, int, int, tuple[int, int, int, int]]]:
    """
    Odtwarza zapisany strumień obserwacji (lista {frame_idx, observations}) i zwraca
    wiersze (camera_id, frame_idx, global_id, box) do zapisu w formacie MOT.
    Gdy podano listę `events`, dopisuje do niej zdarzenia decyzji o trackletach (diagnostyka).
    """
    from src.wildtrack_geometry import in_area

    associator = MultiCameraAssociator(mode, **params, record_events=events is not None)
    kept: list[tuple[int, int, int, tuple]] = []
    for frame in sorted(frames, key=lambda f: f["frame_idx"]):
        obs = frame["observations"]
        if roi is not None:
            area = (roi["x_min"], roi["x_max"], roi["y_min"], roi["y_max"])
            obs = [o for o in obs if in_area(o["bev"][0], o["bev"][1], area, float(roi.get("margin", 0.0)))]
        associator.update(frame["frame_idx"], obs)
        kept.extend((o["camera_id"], frame["frame_idx"], o["local_track_id"], tuple(o["box"])) for o in obs)
    associator.finalize()
    if events is not None:
        events.extend(associator.events)
    return [(cam, f, associator.global_id(cam, lid), box) for cam, f, lid, box in kept]
