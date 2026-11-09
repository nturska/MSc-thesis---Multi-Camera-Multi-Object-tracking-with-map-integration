"""
Geometria WILDTRACK: homografie obraz → plan terenu z oficjalnej kalibracji.

Plan terenu to płaszczyzna z = 0 w układzie świata zbioru (centymetry). Dla płaszczyzny
z = 0 rzut kamery redukuje się do homografii H_świat→obraz = K [r1 r2 t], więc
H_obraz→świat = (K [r1 r2 t])^-1. Siatka adnotacji ma 480 × 1440 komórek po 2,5 cm
z początkiem w (-300, -900) cm; `positionID` koduje komórkę jako x + 480·y.

Użycie:
    python -m src.wildtrack_geometry            # zapis data/calibration/wildtrack/C*.npy + raport błędu
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SYSTEM_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = SYSTEM_DIR / "data" / "WILDTRACK"
DEFAULT_OUT_DIR = SYSTEM_DIR / "data" / "calibration" / "wildtrack"

CAMERA_FILES = ("CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3")
CAMERA_NAMES = tuple(f"C{i}" for i in range(1, 8))

GRID_SHAPE = (480, 1440)
GRID_CELL_CM = 2.5
GRID_ORIGIN_CM = (-300.0, -900.0)
ANNOTATED_AREA_CM = (
    GRID_ORIGIN_CM[0],
    GRID_ORIGIN_CM[0] + GRID_SHAPE[0] * GRID_CELL_CM,
    GRID_ORIGIN_CM[1],
    GRID_ORIGIN_CM[1] + GRID_SHAPE[1] * GRID_CELL_CM,
)


def position_to_world(position_id: int) -> tuple[float, float]:
    x = GRID_ORIGIN_CM[0] + GRID_CELL_CM * (position_id % GRID_SHAPE[0])
    y = GRID_ORIGIN_CM[1] + GRID_CELL_CM * (position_id // GRID_SHAPE[0])
    return x, y


def footpoint(box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Środek dolnej krawędzi ramki xyxy — punkt styku sylwetki z podłożem."""
    x1, _, x2, y2 = box
    return (x1 + x2) / 2.0, y2


def project(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    p = H @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def _read_intrinsics(path: Path) -> np.ndarray:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        return fs.getNode("camera_matrix").mat()
    finally:
        fs.release()


def _read_extrinsics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(path).getroot()
    rvec = np.array(root.find("rvec").text.split(), dtype=np.float64)
    tvec = np.array(root.find("tvec").text.split(), dtype=np.float64)
    return rvec, tvec


def image_to_ground_homography(K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    world_to_image = K @ np.column_stack([R[:, 0], R[:, 1], tvec])
    H = np.linalg.inv(world_to_image)
    return H / H[2, 2]


def load_homographies(root: Path = DEFAULT_ROOT) -> dict[str, np.ndarray]:
    """{C1..C7: H obraz→plan [cm]}; obrazy Image_subsets są bez dystorsji (intrinsic_zero)."""
    calib = root / "calibrations"
    missing = [
        str(p) for stem in CAMERA_FILES
        for p in (calib / "intrinsic_zero" / f"intr_{stem}.xml", calib / "extrinsic" / f"extr_{stem}.xml")
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Brak {len(missing)} plików kalibracji WILDTRACK, np. {missing[0]}. "
            f"Oczekiwany układ: {calib}/intrinsic_zero/intr_<kamera>.xml i {calib}/extrinsic/extr_<kamera>.xml"
        )
    out = {}
    for name, stem in zip(CAMERA_NAMES, CAMERA_FILES):
        K = _read_intrinsics(calib / "intrinsic_zero" / f"intr_{stem}.xml")
        rvec, tvec = _read_extrinsics(calib / "extrinsic" / f"extr_{stem}.xml")
        out[name] = image_to_ground_homography(K, rvec, tvec)
    return out


def in_area(x: float, y: float, area: tuple[float, float, float, float] = ANNOTATED_AREA_CM, margin: float = 0.0) -> bool:
    x_min, x_max, y_min, y_max = area
    return x_min - margin <= x <= x_max + margin and y_min - margin <= y <= y_max + margin


def projection_errors(root: Path, homographies: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Odległość [cm] rzutu stóp z ramek GT od pozycji GT na siatce, per kamera."""
    errors: dict[str, list[float]] = {name: [] for name in CAMERA_NAMES}
    for ann in sorted((root / "annotations_positions").glob("*.json")):
        for person in json.loads(ann.read_text(encoding="utf-8")):
            gx, gy = position_to_world(int(person["positionID"]))
            for view in person.get("views", []):
                if view["xmin"] < 0 or view["xmax"] <= view["xmin"]:
                    continue
                name = CAMERA_NAMES[int(view["viewNum"])]
                u, v = footpoint((view["xmin"], view["ymin"], view["xmax"], view["ymax"]))
                x, y = project(homographies[name], u, v)
                errors[name].append(float(np.hypot(x - gx, y - gy)))
    report = {}
    for name, values in errors.items():
        arr = np.asarray(values)
        report[name] = {
            "n": int(arr.size),
            "median_cm": round(float(np.median(arr)), 2) if arr.size else None,
            "p90_cm": round(float(np.percentile(arr, 90)), 2) if arr.size else None,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Homografie WILDTRACK z oficjalnej kalibracji")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    homographies = load_homographies(args.root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, H in homographies.items():
        np.save(args.out_dir / f"{name}.npy", H)
    report = projection_errors(args.root, homographies)
    (args.out_dir / "projection_error.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Zapisano homografie: {args.out_dir}")
    for name, r in report.items():
        print(f"  {name}: n={r['n']} mediana={r['median_cm']} cm p90={r['p90_cm']} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
