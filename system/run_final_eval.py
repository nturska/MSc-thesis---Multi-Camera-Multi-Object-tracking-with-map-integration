#!/usr/bin/env python3
"""
Ewaluacja końcowa: zamrożona konfiguracja → zbiór ewaluacji końcowej (jednokrotnie).

Sprawdza integralność configs/frozen/frozen_config.yaml i zgodność protocol.yaml,
odmawia przy niezatwierdzonych zmianach w kodzie (chyba że --allow-dirty) oraz
gdy ewaluacja tej konfiguracji już się zakończyła (chyba że --force --reason).

Z --reid-ablation dodatkowo uruchamia bliźniaka zamrożonej konfiguracji z przełączonym
Re-ID (osnet ↔ none). Jest to zadeklarowane z góry porównanie raportowe —
nie zmienia zamrożonej konfiguracji.

Wyniki: results/final/<frozen_id>/
  per_sequence.csv, final_table.tex, [reid_ablation.csv, reid_ablation.tex],
  frozen_config.yaml (kopia), manifest.json

Użycie (z katalogu system/):
  python run_final_eval.py --dry-run
  python run_final_eval.py --reid-ablation
  python run_final_eval.py --smoke              # 1 sekwencja, 30 klatek, bez blokady
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import shutil
import sys
from pathlib import Path

from src.experiment_runner import (
    TRACKERS_WITHOUT_REID,
    osnet_weights_missing,
    prepare_dataset_section,
    run_config,
    set_reid,
)
from src.freeze import DEFAULT_FROZEN_PATH, check_final_lock, final_results_dir, load_frozen, write_manifest
from src.protocol import (
    ProtocolError,
    assert_data_ready,
    config_fingerprint,
    git_info,
    hardware_info,
    load_protocol,
    utc_now,
)
from src.selection import ablation_rows, ablation_table_tex, final_table_tex, pair_reid_ablation, summarize


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )


def counterpart_extractor(frozen_reid: str, protocol_extractor: str) -> str:
    return protocol_extractor if frozen_reid == "none" else "none"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ewaluacja końcowa zamrożonej konfiguracji")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--frozen", default=str(DEFAULT_FROZEN_PATH))
    parser.add_argument("--reid-ablation", action="store_true", help="Dodatkowo bliźniak z przełączonym Re-ID")
    parser.add_argument("--allow-dirty", action="store_true", help="Pozwól na niezatwierdzone zmiany (odnotowane)")
    parser.add_argument("--force", action="store_true", help="Powtórz zakończoną ewaluację (wymaga --reason)")
    parser.add_argument("--reason", default=None)
    parser.add_argument("--smoke", action="store_true", help="1 sekwencja, 30 klatek, bez blokady i manifestu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    protocol = load_protocol(args.protocol)
    try:
        frozen = load_frozen(Path(args.frozen), protocol)
    except ProtocolError as exc:
        print(f"BŁĄD: {exc}")
        return 1

    frozen_id = frozen["frozen_id"]
    out_dir = final_results_dir(("smoke-" if args.smoke else "") + frozen_id)
    setup_logging(out_dir / "final_eval.log")
    seqs = protocol.sequences("final_eval")
    if args.smoke:
        seqs = seqs[:1]

    cfg = prepare_dataset_section(copy.deepcopy(frozen["config"]), protocol)
    if config_fingerprint(cfg) != frozen["config_sha"]:
        logging.error("Konfiguracja przebiegu różni się od zamrożonej — przerwano.")
        return 1

    runs = [("final", cfg)]
    if args.reid_ablation:
        if cfg["sct_tracker"]["name"] in TRACKERS_WITHOUT_REID:
            logging.error("Zamrożony tracker %s nie używa Re-ID — --reid-ablation nie ma sensu.", cfg["sct_tracker"]["name"])
            return 1
        twin = copy.deepcopy(cfg)
        frozen_reid = cfg["reid"]["extractor"]
        set_reid(twin, counterpart_extractor(frozen_reid, protocol.reid_ablation.get("extractor", "osnet")))
        assert config_fingerprint(twin, include_reid=False) == frozen["config_sha_no_reid"]
        runs.append(("final_reid_counterpart", twin))

    w = frozen["selection"]["winner"]
    logging.info("Zamrożona konfiguracja %s: %s | %s | conf=%.2f | reid=%s", frozen_id, w["model"], w["tracker"], w["conf"], w["reid"])
    logging.info("Zbiór ewaluacji końcowej: %s", seqs)
    for stage, c in runs:
        logging.info("  %s: reid=%s sha=%s", stage, c["reid"]["extractor"], config_fingerprint(c)[:12])
    if args.dry_run:
        return 0

    git = git_info()
    if git["dirty"] and not args.allow_dirty and not args.smoke:
        logging.error("Niezatwierdzone zmiany w kodzie: %s. Zatwierdź je albo użyj --allow-dirty.", git["dirty_files"])
        return 1
    try:
        attempts = [] if args.smoke else check_final_lock(out_dir, force=args.force, reason=args.reason)
        assert_data_ready(protocol, seqs)
    except ProtocolError as exc:
        logging.error("%s", exc)
        return 1
    if any(c["reid"]["extractor"] == "osnet" for _, c in runs) and (missing := osnet_weights_missing()):
        logging.error("Brak wag OSNet: %s", missing)
        return 1

    manifest = {
        "frozen_id": frozen_id,
        "status": "started",
        "started_at": utc_now(),
        "sequences": seqs,
        "git": git,
        "hardware": hardware_info(),
        "frozen_commit": frozen["provenance"]["git"]["commit"],
        "attempts": [*attempts, {"started_at": utc_now(), "reason": args.reason}],
    }
    if git["commit"] != frozen["provenance"]["git"]["commit"]:
        logging.warning("Commit różni się od commita zamrożenia (%s vs %s) — odnotowano w manifeście.",
                        git["commit"][:10], frozen["provenance"]["git"]["commit"][:10])
    if not args.smoke:
        write_manifest(out_dir, manifest)
        shutil.copy2(args.frozen, out_dir / "frozen_config.yaml")

    csv_path = out_dir / "per_sequence.csv"
    if csv_path.is_file():
        csv_path.unlink()
    all_rows = []
    for stage, c in runs:
        logging.info("=" * 72)
        logging.info("%s (reid=%s)", stage, c["reid"]["extractor"])
        rows = run_config(
            c,
            protocol,
            split="final_eval",
            seqs=seqs,
            stage=stage,
            prefix="smoke-final" if args.smoke else "final",
            csv_path=csv_path,
            git=git,
            max_frames=30 if args.smoke else None,
            status_ok="smoke" if args.smoke else "ok",
        )
        if any(r["status"] not in ("ok", "smoke") for r in rows):
            logging.error("Przebieg %s nieudany — szczegóły w %s", stage, csv_path)
            return 1
        all_rows.extend(rows)

    if args.smoke:
        logging.info("Smoke zakończony: %s", csv_path)
        return 0

    final_rows = [r for r in all_rows if r["stage"] == "final"]
    caption = (
        f"Wyniki końcowe zamrożonej konfiguracji ({w['model'].removesuffix('.pt')}, {w['tracker']}, "
        f"conf={w['conf']:.2f}, Re-ID: {w['reid']}) na zbiorze ewaluacji końcowej. "
        "COMBINED -- agregacja TrackEval. Źródło: opracowanie własne."
    ).replace("_", r"\_")
    (out_dir / "final_table.tex").write_text(final_table_tex(final_rows, caption, "tab:wyniki_koncowe"), encoding="utf-8")

    if args.reid_ablation:
        candidates, _ = summarize(all_rows, protocol, "final_eval")
        extractor = protocol.reid_ablation.get("extractor", "osnet")
        pairs = pair_reid_ablation(candidates, extractor)
        rows = ablation_rows(pairs)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out_dir / "reid_ablation.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tex = ablation_table_tex(pairs, "zbiorze ewaluacji końcowej (" + ", ".join(seqs) + ")", "tab:reid_ablacja_koncowa")
        (out_dir / "reid_ablation.tex").write_text(tex, encoding="utf-8")

    manifest.update(status="completed", finished_at=utc_now())
    write_manifest(out_dir, manifest)

    logging.info("WYNIKI KOŃCOWE (%s):", ", ".join(seqs))
    for r in final_rows:
        logging.info("  %-10s HOTA=%6.2f MOTA=%6.2f IDF1=%6.2f IDSW=%s", r["seq"], float(r["HOTA"]), float(r["MOTA"]), float(r["IDF1"]), r["IDSW"])
    logging.info("Zapisano w %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
