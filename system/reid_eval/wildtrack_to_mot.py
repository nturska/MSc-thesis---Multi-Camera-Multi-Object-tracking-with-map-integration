"""Konwersja adnotacji WILDTRACK → format MOT Challenge (TrackEval)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("wildtrack_to_mot")

SYSTEM_DIR = Path(__file__).resolve().parents[1]


def convert(
    wildtrack_root: Path,
    out_root: Path,
    cameras: list[str] | None = None,
) -> None:
    cameras = cameras or [f"C{i}" for i in range(1, 8)]
    ann_dir = wildtrack_root / "annotations_positions"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"Brak annotations_positions: {ann_dir}")

    # Mapa: camera_index -> lista linii gt + set klatek
    gt_lines: dict[str, list[str]] = {c: [] for c in cameras}
    frames_per_cam: dict[str, set[int]] = {c: set() for c in cameras}
    img_size: dict[str, tuple[int, int]] = {}

    for cam_name in cameras:
        img_dir = wildtrack_root / "Image_subsets" / cam_name
        sample = next(iter(sorted(img_dir.glob("*.png"))), None) or next(iter(sorted(img_dir.glob("*.jpg"))), None)
        if sample is not None:
            im = cv2.imread(str(sample))
            if im is not None:
                h, w = im.shape[:2]
                img_size[cam_name] = (w, h)

    for ann_path in sorted(ann_dir.glob("*.json")):
        token = ann_path.stem
        try:
            # TrackEval / MOT oczekuje numeru klatki 1-based; używamy kolejności plików
            frame_raw = int(token)
        except ValueError:
            continue
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        for person in data:
            pid = int(person["personID"])
            if pid < 0:
                continue
            for view in person.get("views", []):
                cam_idx = int(view["viewNum"])
                if cam_idx < 0 or cam_idx >= len(cameras):
                    continue
                cam_name = cameras[cam_idx]
                xmin, ymin = int(view["xmin"]), int(view["ymin"])
                xmax, ymax = int(view["xmax"]), int(view["ymax"])
                if xmin < 0 or ymin < 0 or xmax <= xmin or ymax <= ymin:
                    continue
                w, h = xmax - xmin, ymax - ymin
                # frame index: WILDTRACK token / 5 + 1  (klatki co 5)
                frame_id = frame_raw // 5 + 1
                # MOT: frame,id,x,y,w,h,conf,class,visibility
                gt_lines[cam_name].append(
                    f"{frame_id},{pid},{xmin},{ymin},{w},{h},1,1,1.0"
                )
                frames_per_cam[cam_name].add(frame_id)

    out_root.mkdir(parents=True, exist_ok=True)
    for cam_name in cameras:
        seq_name = f"WILDTRACK_{cam_name}"
        seq_dir = out_root / seq_name
        gt_dir = seq_dir / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        gt_path = gt_dir / "gt.txt"
        lines = sorted(gt_lines[cam_name], key=lambda ln: (int(ln.split(",")[0]), int(ln.split(",")[1])))
        gt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        n_frames = max(frames_per_cam[cam_name]) if frames_per_cam[cam_name] else 0
        w, h = img_size.get(cam_name, (1920, 1080))
        # fps WILDTRACK ≈ 2 Hz (co 5 klatek z 10 fps źródła) — używamy 2
        seqinfo = (
            "[Sequence]\n"
            f"name={seq_name}\n"
            "imDir=img1\n"
            "frameRate=2\n"
            f"seqLength={n_frames}\n"
            f"imWidth={w}\n"
            f"imHeight={h}\n"
            "imExt=.png\n"
        )
        (seq_dir / "seqinfo.ini").write_text(seqinfo, encoding="utf-8")
        # opcjonalny symlink/kopia nie jest wymagana przez TrackEval gdy SKIP_SPLIT_FOL
        logger.info("Zapisano %s (%d ramek GT, %d linii)", seq_name, n_frames, len(lines))

    logger.info("WILDTRACK MOT GT → %s", out_root)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WILDTRACK → MOT Challenge GT")
    parser.add_argument("--wildtrack-root", default=str(SYSTEM_DIR / "data" / "WILDTRACK"))
    parser.add_argument("--out-root", default=str(SYSTEM_DIR / "data" / "WILDTRACK_MOT" / "train"))
    args = parser.parse_args(argv)
    convert(Path(args.wildtrack_root), Path(args.out_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
