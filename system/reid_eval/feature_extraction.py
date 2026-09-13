"""
Wspólny interfejs ekstraktorów Re-ID.

BaseReIDExtractor.extract(crops) -> np.ndarray [N, D] (L2-normalized float32)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.device import get_torch_device

logger = logging.getLogger(__name__)

SYSTEM_DIR = Path(__file__).resolve().parents[1]


def _resolve_path(path: str | Path | None) -> Path | None:
    if path is None or path == "":
        return None
    p = Path(path)
    if not p.is_absolute():
        p = SYSTEM_DIR / p
    return p


def l2_normalize(feats: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    feats = np.asarray(feats, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats.reshape(1, -1)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return feats / norms


def preprocess_crops(
    crops: Sequence[np.ndarray],
    input_size: tuple[int, int],
    *,
    imagenet_norm: bool = True,
) -> torch.Tensor:
    """
    crops: lista BGR uint8 (OpenCV).
    input_size: (H, W)
    Zwraca tensor BCHW float32 na CPU (przeniesienie na device w ekstraktorze).
    """
    h, w = int(input_size[0]), int(input_size[1])
    batch = np.zeros((len(crops), 3, h, w), dtype=np.float32)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    for i, crop in enumerate(crops):
        if crop is None or crop.size == 0:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)
        if imagenet_norm:
            arr = (arr - mean) / std
        batch[i] = arr
    return torch.from_numpy(batch)


class BaseReIDExtractor(ABC):
    """Abstrakcja wspólna dla wszystkich backendów Re-ID."""

    name: str = "base"
    embedding_dim: int = 0
    input_size: tuple[int, int] = (256, 128)

    def __init__(
        self,
        *,
        name: str,
        embedding_dim: int,
        input_size: Sequence[int] = (256, 128),
        min_crop_size: int = 10,
        device: torch.device | None = None,
    ):
        self.name = name
        self.embedding_dim = int(embedding_dim)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.min_crop_size = int(min_crop_size)
        self.device = device or get_torch_device()

    @abstractmethod
    def _forward_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """batch: BCHW na self.device → [B, D] (bez L2)."""

    def extract(self, crops: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """
        Wyodrębnia L2-znormalizowane embeddingi.

        Returns:
            np.ndarray float32 o kształcie (N, D). Dla pustej listy: (0, D).
        """
        if isinstance(crops, np.ndarray) and crops.ndim == 4:
            crop_list = [crops[i] for i in range(crops.shape[0])]
        else:
            crop_list = list(crops) if crops is not None else []

        if not crop_list:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        valid_idx: list[int] = []
        valid_crops: list[np.ndarray] = []
        for i, c in enumerate(crop_list):
            if c is None or getattr(c, "size", 0) == 0:
                continue
            if c.shape[0] < self.min_crop_size or c.shape[1] < self.min_crop_size:
                continue
            valid_idx.append(i)
            valid_crops.append(c)

        out = np.zeros((len(crop_list), self.embedding_dim), dtype=np.float32)
        if not valid_crops:
            return out

        batch = preprocess_crops(valid_crops, self.input_size).to(self.device)
        with torch.inference_mode():
            feats = self._forward_batch(batch)
            feats = F.normalize(feats.float(), p=2, dim=1)
        feats_np = feats.detach().cpu().numpy().astype(np.float32)
        for j, idx in enumerate(valid_idx):
            out[idx] = feats_np[j]
        return out

    def extract_from_frame(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        """Pojedynczy crop z ramki BGR; zwraca (1, D) lub None."""
        x1, y1, x2, y2 = map(int, box[:4])
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < self.min_crop_size or crop.shape[1] < self.min_crop_size:
            return None
        feats = self.extract([crop])
        if feats.shape[0] == 0 or np.linalg.norm(feats[0]) < 1e-12:
            return None
        return feats[0:1]

    def warmup(self, n: int = 10) -> None:
        dummy = np.zeros((self.input_size[0], self.input_size[1], 3), dtype=np.uint8)
        for _ in range(max(0, n)):
            _ = self.extract([dummy])


class NoneExtractor(BaseReIDExtractor):
    """Placeholder motion-only — nie generuje sensownych embeddingów."""

    def __init__(self, **kwargs):
        super().__init__(name="none", embedding_dim=0, **{k: v for k, v in kwargs.items() if k != "embedding_dim"})

    def _forward_batch(self, batch: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("NoneExtractor nie generuje cech wyglądu")

    def extract(self, crops: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        n = 0 if crops is None else (crops.shape[0] if isinstance(crops, np.ndarray) else len(list(crops)))
        return np.zeros((n, 0), dtype=np.float32)

    def extract_from_frame(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        return None

    def warmup(self, n: int = 10) -> None:
        return


class OSNetExtractor(BaseReIDExtractor):
    def __init__(self, weights_path: str | Path, **kwargs):
        super().__init__(name="osnet", embedding_dim=512, **kwargs)
        path = _resolve_path(weights_path)
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"Brak wag OSNet: {weights_path}. Uruchom: python -m reid_eval.download_weights --models osnet"
            )

        self.model = self._load_model(path)
        self.model.to(self.device)
        self.model.eval()
        logger.info("OSNet załadowany z %s (device=%s)", path, self.device)

    def _load_model(self, path: Path) -> nn.Module:
        from reid_eval.backbones.osnet import load_osnet_x1_0_weights

        return load_osnet_x1_0_weights(str(path), num_classes=1)

    def _forward_batch(self, batch: torch.Tensor) -> torch.Tensor:
        out = self.model(batch)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.ndim > 2:
            out = out.view(out.size(0), -1)
        return out


class OnnxReIDExtractor(BaseReIDExtractor):
    """Uniwersalny ekstraktor ONNX Runtime (FastReID / TransReID / PersonViT)."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        name: str,
        embedding_dim: int,
        input_size: Sequence[int] = (256, 128),
        **kwargs,
    ):
        super().__init__(name=name, embedding_dim=embedding_dim, input_size=input_size, **kwargs)
        path = _resolve_path(onnx_path)
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"Brak ONNX dla {name}: {onnx_path}. "
                f"Uruchom download_weights / export_to_onnx (osobne env)."
            )
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        if out_shape and isinstance(out_shape[-1], int) and out_shape[-1] > 0:
            self.embedding_dim = int(out_shape[-1])
        logger.info("ONNX ReID '%s' załadowany z %s (dim=%d)", name, path, self.embedding_dim)

    def _forward_batch(self, batch: torch.Tensor) -> torch.Tensor:
        arr = batch.detach().cpu().numpy().astype(np.float32)
        outs = self.session.run(None, {self.input_name: arr})[0]
        return torch.from_numpy(np.asarray(outs, dtype=np.float32))


class UltralyticsReIDBridge:
    """
    Most `(img, dets_xywh) -> list[np.ndarray|None]` kompatybilny z Ultralytics Deep OC-SORT.
    """

    def __init__(self, extractor: BaseReIDExtractor):
        self.extractor = extractor

    def __call__(self, img: np.ndarray, dets: np.ndarray) -> list[np.ndarray | None]:
        if dets is None or len(dets) == 0:
            return []
        dets = np.asarray(dets, dtype=np.float32)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        # xywh → xyxy
        cx, cy, w, h = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        crops: list[np.ndarray] = []
        valid: list[bool] = []
        ih, iw = img.shape[:2]
        for box in boxes:
            xa, ya, xb, yb = map(int, box)
            xa, ya = max(0, xa), max(0, ya)
            xb, yb = min(iw, xb), min(ih, yb)
            crop = img[ya:yb, xa:xb]
            ok = crop.size > 0 and crop.shape[0] >= self.extractor.min_crop_size and crop.shape[1] >= self.extractor.min_crop_size
            valid.append(ok)
            crops.append(crop if ok else np.zeros((32, 16, 3), dtype=np.uint8))
        feats = self.extractor.extract(crops)
        out: list[np.ndarray | None] = []
        for i, ok in enumerate(valid):
            if not ok or np.linalg.norm(feats[i]) < 1e-12:
                out.append(None)
            else:
                out.append(feats[i].astype(np.float32))
        return out


def load_reid_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    cfg_path = _resolve_path(path) if path else SYSTEM_DIR / "configs" / "reid_benchmark.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_extractor(
    model_key: str,
    reid_cfg: dict[str, Any] | None = None,
    *,
    override_input_size: Sequence[int] | None = None,
    device: torch.device | None = None,
) -> BaseReIDExtractor:
    """Factory: buduje ekstraktor na podstawie reid_benchmark.yaml."""
    cfg = reid_cfg or load_reid_config()
    models = cfg.get("models", {})
    if model_key not in models:
        raise KeyError(f"Nieznany model Re-ID: {model_key}. Dostępne: {list(models)}")
    m = models[model_key]
    min_crop = int(cfg.get("min_crop_size", 10))
    unified = cfg.get("unified_input_size", [256, 128])
    input_size = override_input_size or m.get("input_size") or unified
    common = dict(min_crop_size=min_crop, device=device, input_size=input_size)

    backend = str(m.get("backend", "native")).lower()
    if model_key == "none" or backend == "none":
        return NoneExtractor(**common)

    if model_key == "osnet" or (backend == "native" and "osnet" in model_key):
        return OSNetExtractor(m["weights_path"], **common)

    if backend == "onnx":
        onnx_path = m.get("onnx_path")
        return OnnxReIDExtractor(
            onnx_path,
            name=str(m.get("name", model_key)),
            embedding_dim=int(m.get("embedding_dim", 512)),
            input_size=input_size,
            min_crop_size=min_crop,
            device=device,
        )

    raise ValueError(f"Nieobsługiwany backend '{backend}' dla modelu '{model_key}'")
