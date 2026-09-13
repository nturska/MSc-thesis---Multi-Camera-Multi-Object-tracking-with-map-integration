"""Pobieranie wag Re-ID + weryfikacja SHA256 + aktualizacja reid_benchmark.yaml."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

SYSTEM_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CFG = SYSTEM_DIR / "configs" / "reid_benchmark.yaml"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_weights")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Pobieranie %s → %s", url, dest)
    urllib.request.urlretrieve(url, dest)


def try_hf_download(repo: str, filename: str, dest: Path) -> bool:
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest.parent))
        src = Path(path)
        if src.resolve() != dest.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
        return dest.exists()
    except Exception as exc:
        logger.warning("HF download nieudany (%s/%s): %s", repo, filename, exc)
        return False


def update_sha_in_cfg(cfg_path: Path, model_key: str, digest: str) -> None:
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("models", {}).setdefault(model_key, {})["weights_sha256"] = digest
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    logger.info("Zapisano sha256 dla %s: %s", model_key, digest)


def ensure_model(model_key: str, m: dict[str, Any], cfg_path: Path) -> None:
    weights = m.get("weights_path")
    url = m.get("source_url") or ""
    expected = (m.get("weights_sha256") or "").strip()
    dest = SYSTEM_DIR / weights if weights and not Path(weights).is_absolute() else Path(weights or "")

    if model_key == "none":
        return

    if dest and dest.exists():
        digest = sha256_file(dest)
        logger.info("%s: plik istnieje (%s), sha256=%s", model_key, dest, digest)
        if expected and expected != digest:
            logger.warning("SHA256 różni się od oczekiwanego w YAML (%s)", expected)
        elif not expected:
            update_sha_in_cfg(cfg_path, model_key, digest)
        return

    downloaded = False
    if m.get("hf_repo") and m.get("hf_file"):
        downloaded = try_hf_download(m["hf_repo"], m["hf_file"], dest)

    if not downloaded and url:
        try:
            download(url, dest)
            downloaded = dest.exists()
        except Exception as exc:
            logger.error("Nie udało się pobrać %s: %s", model_key, exc)

    if downloaded and dest.exists():
        digest = sha256_file(dest)
        update_sha_in_cfg(cfg_path, model_key, digest)
        logger.info("OK %s → %s", model_key, dest)
    else:
        logger.warning(
            "Brak wag dla '%s'. Dla backend=onnx wymagany też plik: %s "
            "(eksport w osobnym env — patrz reid_eval/export_to_onnx.md).",
            model_key,
            m.get("onnx_path"),
        )

    onnx = m.get("onnx_path")
    if onnx:
        onnx_path = SYSTEM_DIR / onnx if not Path(onnx).is_absolute() else Path(onnx)
        if not onnx_path.exists():
            logger.warning("Brak ONNX: %s — Etap 1/2 dla '%s' wymaga eksportu.", onnx_path, model_key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pobierz wagi Re-ID i zweryfikuj SHA256")
    parser.add_argument("--config", default=str(DEFAULT_CFG))
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Lista modeli (domyślnie wszystkie oprócz none)",
    )
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = SYSTEM_DIR / cfg_path
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    models = cfg.get("models", {})
    keys = args.models or [k for k in models if k != "none"]
    for key in keys:
        if key not in models:
            logger.error("Nieznany model: %s", key)
            continue
        ensure_model(key, models[key], cfg_path)

    logger.info(
        "Strategia zależności: OSNet natywnie w mtmc_env; "
        "FastReID/TransReID/PersonViT przez ONNX (osobne env do eksportu)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
