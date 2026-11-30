"""
Protokół eksperymentów MOT17: podział sekwencji, kontrola danych, odciski konfiguracji
oraz informacje o wersji kodu i sprzęcie.

Uruchomienie jako moduł sprawdza kompletność danych dla obu zbiorów:
  python -m src.protocol
"""

from __future__ import annotations

import configparser
import copy
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

SYSTEM_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = SYSTEM_DIR.parent
DEFAULT_PROTOCOL_PATH = SYSTEM_DIR / "configs" / "protocol.yaml"

SPLIT_NAMES = ("tuning", "final_eval")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Klucze konfiguracji opisujące *gdzie* zapisać wynik, a nie *jak* liczyć —
# pomijane w odcisku, żeby ta sama konfiguracja miała ten sam hash na każdym zbiorze.
_BOOKKEEPING_KEYS: tuple[tuple[str, ...], ...] = (
    ("experiment", "tracker_name"),
    ("experiment", "seq_name"),
    ("experiment", "run_all_sequences"),
    ("datasets", "mot17", "sequences"),
)

# Ścieżki ignorowane przy ocenie, czy kod ma niezatwierdzone zmiany.
_DIRTY_IGNORED_PREFIXES = (
    "system/results/",
    "system/results-model-tracker/",
    "system/configs/frozen/",
    "system/configs/experiment.yaml.grid_backup",
    "system/configs/custom_botsort.yaml",
    "system/configs/runtime_tracker.yaml",
)


class ProtocolError(RuntimeError):
    """Naruszenie protokołu (nakładające się zbiory, sekwencja spoza zbioru, brak danych)."""


@dataclass(frozen=True)
class Protocol:
    path: Path
    sha256: str
    data_root: Path
    split_dir: str
    folder_suffix: str
    expected_frames: dict[str, int]
    splits: dict[str, list[str]]
    tuning_grid: dict[str, Any] = field(default_factory=dict)
    reid_ablation: dict[str, Any] = field(default_factory=dict)
    selection: dict[str, Any] = field(default_factory=dict)

    def sequences(self, split: str) -> list[str]:
        if split not in self.splits:
            raise ProtocolError(f"Nieznany zbiór '{split}'. Dostępne: {list(self.splits)}")
        return list(self.splits[split])

    def folder_name(self, seq: str) -> str:
        return f"{seq}-{self.folder_suffix}"

    def base_name(self, folder: str) -> str:
        suffix = f"-{self.folder_suffix}"
        return folder[: -len(suffix)] if folder.endswith(suffix) else folder

    def split_of(self, seq: str) -> str | None:
        base = self.base_name(seq)
        for name, seqs in self.splits.items():
            if base in seqs:
                return name
        return None

    def assert_in_split(self, seqs: list[str], split: str) -> None:
        allowed = set(self.sequences(split))
        outside = sorted({self.base_name(s) for s in seqs} - allowed)
        if outside:
            raise ProtocolError(
                f"Sekwencje {outside} nie należą do zbioru '{split}' ({sorted(allowed)}). "
                "Protokół nie pozwala mieszać zbiorów."
            )


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_protocol(path: str | Path | None = None) -> Protocol:
    proto_path = Path(path) if path is not None else DEFAULT_PROTOCOL_PATH
    with open(proto_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ProtocolError(f"Nieprawidłowy plik protokołu: {proto_path}")

    splits = {name: list(raw.get("splits", {}).get(name, [])) for name in SPLIT_NAMES}
    for name, seqs in splits.items():
        if not seqs:
            raise ProtocolError(f"Zbiór '{name}' w {proto_path} jest pusty.")
        if len(set(seqs)) != len(seqs):
            raise ProtocolError(f"Zbiór '{name}' zawiera powtórzone sekwencje: {seqs}")
    overlap = set(splits["tuning"]) & set(splits["final_eval"])
    if overlap:
        raise ProtocolError(f"Zbiory strojenia i ewaluacji końcowej nakładają się: {sorted(overlap)}")

    expected = {str(k): int(v) for k, v in (raw.get("expected_frames") or {}).items()}
    missing_expected = [s for seqs in splits.values() for s in seqs if s not in expected]
    if missing_expected:
        raise ProtocolError(f"Brak expected_frames dla: {missing_expected}")

    data_root = Path(raw.get("data_root", "data/MOT17"))
    if not data_root.is_absolute():
        data_root = SYSTEM_DIR / data_root

    return Protocol(
        path=proto_path,
        sha256=file_sha256(proto_path),
        data_root=data_root,
        split_dir=str(raw.get("split_dir", "train")),
        folder_suffix=str(raw.get("folder_suffix", "FRCNN")),
        expected_frames=expected,
        splits=splits,
        tuning_grid=dict(raw.get("tuning_grid") or {}),
        reid_ablation=dict(raw.get("reid_ablation") or {}),
        selection=dict(raw.get("selection") or {}),
    )


def check_sequence_data(protocol: Protocol, seq: str) -> list[str]:
    """Zwraca listę problemów z danymi sekwencji (pusta lista = dane kompletne)."""
    seq_dir = protocol.data_root / protocol.split_dir / protocol.folder_name(seq)
    problems: list[str] = []
    if not seq_dir.is_dir():
        return [f"{seq}: brak katalogu {seq_dir}"]

    ini_path = seq_dir / "seqinfo.ini"
    gt_path = seq_dir / "gt" / "gt.txt"
    img_dir = seq_dir / "img1"
    seq_length: int | None = None
    if ini_path.is_file():
        ini = configparser.ConfigParser()
        ini.read(ini_path)
        seq_length = int(ini["Sequence"]["seqLength"])
    else:
        problems.append(f"{seq}: brak {ini_path}")
    if not gt_path.is_file():
        problems.append(f"{seq}: brak {gt_path}")
    n_images = sum(1 for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS) if img_dir.is_dir() else 0
    if n_images == 0:
        problems.append(f"{seq}: brak obrazów w {img_dir}")

    expected = protocol.expected_frames[seq]
    if seq_length is not None and seq_length != expected:
        problems.append(f"{seq}: seqLength={seq_length}, oczekiwano {expected} (niepełna lub przycięta kopia?)")
    if n_images and n_images != expected:
        problems.append(f"{seq}: {n_images} obrazów w img1/, oczekiwano {expected}")
    return problems


def assert_data_ready(protocol: Protocol, seqs: list[str]) -> None:
    problems = [p for seq in seqs for p in check_sequence_data(protocol, protocol.base_name(seq))]
    if problems:
        raise ProtocolError(
            "Dane MOT17 są niekompletne:\n  " + "\n  ".join(problems)
            + "\nPobierz pełne sekwencje do "
            f"{protocol.data_root / protocol.split_dir} (python run.py download-data)."
        )


def _drop_path(cfg: dict[str, Any], path: tuple[str, ...]) -> None:
    node: Any = cfg
    for key in path[:-1]:
        if not isinstance(node, dict) or key not in node:
            return
        node = node[key]
    if isinstance(node, dict):
        node.pop(path[-1], None)


def config_fingerprint(cfg: dict[str, Any], *, include_reid: bool = True) -> str:
    """
    SHA-256 (pełny hex) parametrów wpływających na wynik.

    include_reid=False pomija sekcję `reid` — dwa przebiegi z tym samym odciskiem
    bez Re-ID różnią się wyłącznie ekstraktorem (warunek poprawnej ablacji).
    """
    payload = copy.deepcopy(cfg)
    for path in _BOOKKEEPING_KEYS:
        _drop_path(payload, path)
    if not include_reid:
        payload.pop("reid", None)
    blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.rstrip()


def parse_porcelain(status: str) -> list[str]:
    """Ścieżki z `git status --porcelain` (format `XY ścieżka`; X bywa spacją)."""
    dirty_files = []
    for line in status.splitlines():
        path = line[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if not path or path.endswith(".DS_Store") or path.startswith(_DIRTY_IGNORED_PREFIXES):
            continue
        dirty_files.append(path)
    return dirty_files


def git_info(repo_dir: Path = REPO_DIR) -> dict[str, Any]:
    """Commit, gałąź i lista niezatwierdzonych zmian w kodzie systemu."""
    commit = _git(["rev-parse", "HEAD"], repo_dir)
    dirty_files = parse_porcelain(_git(["status", "--porcelain", "--ignore-submodules=dirty", "--", "system"], repo_dir) or "")
    return {
        "commit": commit or "unknown",
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir) or "unknown",
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "trackeval_commit": _git(["rev-parse", "HEAD"], SYSTEM_DIR / "TrackEval") or "unknown",
    }


def package_versions() -> dict[str, str]:
    from importlib import metadata

    versions = {"python": sys.version.split()[0]}
    for pkg in ("ultralytics", "torch", "numpy", "opencv-python", "scipy"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _total_ram_gb() -> float | None:
    import os

    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (AttributeError, ValueError, OSError):
        return None


def _cpu_model() -> str:
    import platform

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if out.stdout.strip():
            return out.stdout.strip()
    return platform.processor() or platform.machine()


def _nvidia_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def hardware_info() -> dict[str, Any]:
    """Sprzęt, na którym mierzono czas przetwarzania (do opisu FPS w pracy)."""
    import os
    import platform

    info: dict[str, Any] = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
    }
    try:
        import torch

        info["torch_device"] = (
            "cuda" if torch.cuda.is_available()
            else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "cpu"
        )
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_memory_gb"] = round(props.total_memory / 1024**3, 1)
            info["cuda"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
            info["nvidia_driver"] = _nvidia_driver()
    except ImportError:
        info["torch_device"] = "torch-not-installed"
    return info


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    protocol = load_protocol()
    print(f"Protokół: {protocol.path} (sha256 {protocol.sha256[:12]})")
    ok = True
    for split in SPLIT_NAMES:
        print(f"\n[{split}] {', '.join(protocol.sequences(split))}")
        for seq in protocol.sequences(split):
            problems = check_sequence_data(protocol, seq)
            if problems:
                ok = False
                for p in problems:
                    print(f"  BRAK  {p}")
            else:
                print(f"  OK    {seq} ({protocol.expected_frames[seq]} klatek)")
    print("\nDane kompletne." if ok else "\nDane NIEKOMPLETNE — eksperymenty odmówią uruchomienia.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
