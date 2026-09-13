"""Podsumowanie wyników Etapu 1 + 2 pod wklejenie do pracy dyplomowej."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from reid_eval.feature_extraction import load_reid_config

SYSTEM_DIR = Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(row: dict, key: str) -> float | None:
    v = row.get(key, "")
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def summarize(cfg: dict) -> tuple[str, list[dict]]:
    iso_path = SYSTEM_DIR / cfg["paths"]["isolated_csv"]
    e2e_path = SYSTEM_DIR / cfg["paths"]["e2e_csv"]
    iso = [r for r in _read_csv(iso_path) if r.get("status", "ok") in ("ok", "")]
    e2e = [r for r in _read_csv(e2e_path) if r.get("status", "ok") in ("ok", "")]

    lines: list[str] = []
    summary_rows: list[dict] = []

    lines.append("PODSUMOWANIE EWALUACJI RE-ID")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Etap 1 — izolowana ekstrakcja cech (Rank-1 / mAP / latency)")
    lines.append("-" * 60)
    if not iso:
        lines.append("(brak wyników — uruchom: python -m reid_eval.isolated_benchmark)")
    else:
        lines.append(f"{'model':12} {'dataset':10} {'Rank-1':>8} {'mAP':>8} {'ms/crop':>8} {'dim':>6}")
        for r in iso:
            lines.append(
                f"{r.get('model',''):12} {r.get('dataset',''):10} "
                f"{_f(r,'rank1') or 0:8.4f} {_f(r,'map') or 0:8.4f} "
                f"{_f(r,'avg_latency_ms') or 0:8.2f} {r.get('embedding_dim',''):>6}"
            )
            summary_rows.append(
                {
                    "stage": "isolated",
                    "model": r.get("model"),
                    "dataset": r.get("dataset"),
                    "rank1": r.get("rank1"),
                    "map": r.get("map"),
                    "avg_latency_ms": r.get("avg_latency_ms"),
                    "embedding_dim": r.get("embedding_dim"),
                }
            )
        # najlepsze
        by_map = sorted(iso, key=lambda r: _f(r, "map") or -1, reverse=True)
        by_lat = sorted(iso, key=lambda r: _f(r, "avg_latency_ms") or 1e9)
        if by_map:
            best = by_map[0]
            lines.append(
                f"\nNajwyższe mAP: {best.get('model')} na {best.get('dataset')} "
                f"(mAP={best.get('map')}, Rank-1={best.get('rank1')})."
            )
        if by_lat:
            fast = by_lat[0]
            lines.append(
                f"Najniższa latencja: {fast.get('model')} "
                f"({fast.get('avg_latency_ms')} ms/crop, dim={fast.get('embedding_dim')})."
            )

    lines.append("")
    lines.append("Etap 2 — śledzenie end-to-end (HOTA / MOTA / IDF1 / IDSW / FPS)")
    lines.append("-" * 60)
    if not e2e:
        lines.append("(brak wyników — uruchom: python -m reid_eval.e2e_evaluation)")
    else:
        # agregacja średnia po sekwencjach dla MOT17
        agg: dict[tuple, list] = defaultdict(list)
        for r in e2e:
            key = (r.get("dataset"), r.get("detector"), r.get("tracker"), r.get("reid_extractor"))
            agg[key].append(r)

        lines.append(
            f"{'dataset':10} {'tracker':14} {'reid':12} {'HOTA':>7} {'MOTA':>7} {'IDF1':>7} {'IDSW':>7} {'FPS':>7}"
        )
        for key, rows in sorted(agg.items()):
            dataset, detector, tracker, reid = key

            def mean_key(k):
                vals = [_f(x, k) for x in rows]
                vals = [v for v in vals if v is not None]
                return sum(vals) / len(vals) if vals else None

            hota, mota, idf1, idsw, fps = (
                mean_key("hota"),
                mean_key("mota"),
                mean_key("idf1"),
                mean_key("idsw"),
                mean_key("fps"),
            )
            lines.append(
                f"{dataset:10} {tracker:14} {reid:12} "
                f"{(hota or 0):7.2f} {(mota or 0):7.2f} {(idf1 or 0):7.2f} "
                f"{(idsw or 0):7.1f} {(fps or 0):7.2f}"
            )
            summary_rows.append(
                {
                    "stage": "e2e",
                    "dataset": dataset,
                    "detector": detector,
                    "tracker": tracker,
                    "reid_extractor": reid,
                    "hota": f"{hota:.4f}" if hota is not None else "",
                    "mota": f"{mota:.4f}" if mota is not None else "",
                    "idf1": f"{idf1:.4f}" if idf1 is not None else "",
                    "idsw": f"{idsw:.4f}" if idsw is not None else "",
                    "fps": f"{fps:.4f}" if fps is not None else "",
                }
            )

        # porównanie z ByteTrack baseline
        lines.append("")
        lines.append(
            "Uwaga metodologiczna: w Etapie 2 ekstraktor Re-ID podłączono zarówno do asocjacji "
            "lokalnej (SCT) w Deep OC-SORT i Hybrid-SORT, jak i do GlobalTracker. ByteTrack "
            "pozostał wariantem motion-only (baseline)."
        )

    lines.append("")
    text = "\n".join(lines) + "\n"
    return text, summary_rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Podsumowanie wyników Re-ID")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_reid_config(args.config)
    text, rows = summarize(cfg)

    out_txt = SYSTEM_DIR / cfg["paths"]["summary_txt"]
    out_csv = SYSTEM_DIR / cfg["paths"]["summary_csv"]
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(text, encoding="utf-8")

    if rows:
        fields = sorted({k for r in rows for k in r.keys()})
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    print(text)
    print(f"Zapisano: {out_txt}")
    print(f"Zapisano: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
