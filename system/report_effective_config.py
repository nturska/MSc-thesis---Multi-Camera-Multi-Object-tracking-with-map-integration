#!/usr/bin/env python3
"""
Parametry faktycznie użyte przez zamrożoną konfigurację (do tabeli konfiguracji w pracy).

Plik konfiguracji nie mówi wprost, z jakimi wartościami działa tracker: adapter uzupełnia
brakujące pola wartościami domyślnymi (`trackers/adapter.py::_ultralytics_args`) i progami
z sekcji `appearance`, a klasa trackera czyta tylko część z nich. Skrypt buduje tracker tak
samo jak `main.py` (z atrapą ekstraktora, żeby przejść ścieżkę z Re-ID) i odczytuje atrybuty
z obiektu trackera. Do tego dołącza identyfikację wag detektora i ekstraktora cech.

Użycie:
    python run.py effective-config [--frozen configs/frozen/frozen_config.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

SYSTEM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SYSTEM_DIR))

from src.freeze import DEFAULT_FROZEN_PATH, final_results_dir  # noqa: E402

_SCALARS = (bool, int, float, str)


class _ShapeOnlyExtractor:
    """Atrapa ekstraktora: wystarcza, by adapter wstrzyknął enkoder i włączył gałąź wyglądu."""

    def extract(self, crops):  # pragma: no cover - nie jest wywoływana
        raise RuntimeError("Atrapa ekstraktora nie liczy cech")


def _args_read_in_source(cls: type) -> set[str]:
    """Pola `args` czytane w kodzie klasy trackera i jej klas bazowych (`args.x`, `getattr(args, "x"`)."""
    import inspect
    import re

    names: set[str] = set()
    for klass in cls.__mro__:
        if klass is object:
            continue
        try:
            src = inspect.getsource(klass)
        except (OSError, TypeError):
            continue
        names |= set(re.findall(r"\bargs\.(\w+)", src))
        names |= set(re.findall(r"getattr\(\s*(?:self\.)?args\s*,\s*[\"'](\w+)[\"']", src))
    return names


def tracker_parameters(config: dict[str, Any]) -> dict[str, Any]:
    from trackers.adapter import SCTTrackerAdapter

    reid_on = config.get("reid", {}).get("extractor") not in (None, "none")
    adapter = SCTTrackerAdapter(config, device="cpu", reid_extractor=_ShapeOnlyExtractor() if reid_on else None)
    backend = adapter._backend
    attributes = {
        k: v for k, v in sorted(vars(backend).items())
        if isinstance(v, _SCALARS) and not k.startswith("_") and k not in ("frame_id",)
    }
    args = getattr(backend, "args", None)
    passed = {k: v for k, v in sorted(vars(args).items()) if isinstance(v, _SCALARS)} if args is not None else {}
    read = _args_read_in_source(type(backend)) - {"model", "device", "task"}
    used = {k: passed[k] for k in sorted(read) if k in passed}
    return {
        "tracker": adapter.tracker_name,
        "class": f"{type(backend).__module__}.{type(backend).__name__}",
        "encoder": type(getattr(backend, "encoder", None)).__name__,
        "with_reid": bool(passed.get("with_reid", reid_on)),
        "attributes": attributes,
        "args_read_by_tracker": used,
        "args_passed": passed,
        "args_ignored": sorted(k for k in passed if k not in read and k not in ("model", "device")),
    }


def weights_info(doc: dict[str, Any]) -> dict[str, Any]:
    cfg = doc["config"]
    hashes = doc.get("provenance", {}).get("weights_sha256", {})
    det_model = cfg["detection"]["model"]
    info: dict[str, Any] = {
        "detector": {
            "model": det_model,
            "sha256": next((v for k, v in hashes.items() if k.endswith(det_model)), None),
            "classes": cfg["detection"].get("classes"),
            "conf": cfg["detection"]["conf"],
            "nms_iou": cfg["detection"]["iou"],
        }
    }
    extractor = cfg.get("reid", {}).get("extractor")
    bench_rel = cfg.get("reid", {}).get("benchmark_config")
    if extractor not in (None, "none") and bench_rel:
        bench = yaml.safe_load((SYSTEM_DIR / bench_rel).read_text(encoding="utf-8"))
        m = bench["models"][extractor]
        info["reid"] = {
            "extractor": extractor,
            "architecture": m.get("model_name"),
            "weights_path": m.get("weights_path"),
            "source": f"huggingface.co/{m['hf_repo']}/{m['hf_file']}" if m.get("hf_repo") else m.get("source_url"),
            "sha256": m.get("weights_sha256"),
            "embedding_dim": m.get("embedding_dim"),
            "input_size_hw": m.get("input_size"),
            "min_crop_size": cfg["reid"].get("min_crop_size"),
        }
    return info


def _tex_escape(value: Any) -> str:
    text = str(value)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def table_tex(report: dict[str, Any]) -> str:
    w = report["weights"]
    t = report["tracker"]
    rows = [
        ("Detektor", f"\\texttt{{{_tex_escape(w['detector']['model'])}}}, klasa {w['detector']['classes']}, "
                     f"conf = {w['detector']['conf']}, NMS IoU = {w['detector']['nms_iou']}"),
        ("Wagi detektora (SHA-256)", f"\\texttt{{{str(w['detector']['sha256'])[:16]}…}}"),
    ]
    if "reid" in w:
        r = w["reid"]
        rows += [
            ("Ekstraktor cech", f"\\texttt{{{_tex_escape(r['architecture'])}}}, wektor {r['embedding_dim']}, "
                                f"wejście {r['input_size_hw'][0]}$\\times${r['input_size_hw'][1]}"),
            ("Plik wag", f"\\path{{{Path(r['source']).name}}}"),
            ("Wagi ekstraktora (SHA-256)", f"\\texttt{{{str(r['sha256'])[:16]}…}}"),
        ]
    rows.append(("Tracker SCT", f"{_tex_escape(t['tracker'])} (\\texttt{{{_tex_escape(t['class'].rsplit('.', 1)[-1])}}}), "
                                f"enkoder: \\texttt{{{_tex_escape(t['encoder'])}}}"))
    rows += [(f"\\texttt{{{_tex_escape(k)}}}", _tex_escape(v)) for k, v in t["args_read_by_tracker"].items()]
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Parametry zamrożonej konfiguracji: wagi detektora i~ekstraktora cech oraz pola konfiguracji"
        r" trackera faktycznie czytane przez jego implementację (łącznie z~wartościami domyślnymi i~progami"
        r" przejętymi ze wspólnej sekcji \texttt{botsort}). Źródło: opracowanie własne.}",
        r"  \label{tab:konfiguracja_efektywna}",
        r"  \begin{tabular}{l>{\raggedright\arraybackslash}p{0.6\textwidth}}",
        r"    \toprule",
        r"    Parametr & Wartość \\",
        r"    \midrule",
        *[f"    {k} & {v} \\\\" for k, v in rows],
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parametry faktycznie użyte przez zamrożoną konfigurację")
    parser.add_argument("--frozen", default=str(DEFAULT_FROZEN_PATH))
    args = parser.parse_args(argv)

    doc = yaml.safe_load(Path(args.frozen).read_text(encoding="utf-8"))
    report = {
        "frozen_id": doc["frozen_id"],
        "config_sha": doc["config_sha"],
        "weights": weights_info(doc),
        "tracker": tracker_parameters(doc["config"]),
    }
    out_dir = final_results_dir(doc["frozen_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "effective_config.yaml").write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out_dir / "effective_config.tex").write_text(table_tex(report), encoding="utf-8")

    t = report["tracker"]
    print(f"Tracker: {t['tracker']} ({t['class']}), enkoder: {t['encoder']}")
    print("Atrybuty obiektu trackera:")
    for k, v in t["attributes"].items():
        print(f"  {k} = {v}")
    print("Pola args czytane w kodzie trackera:")
    for k, v in t["args_read_by_tracker"].items():
        print(f"  {k} = {v}")
    if t["args_ignored"]:
        print("Pola przekazane w args, których tracker nie czyta:")
        print("  " + ", ".join(t["args_ignored"]))
    print(f"\n✓ {out_dir / 'effective_config.yaml'}\n✓ {out_dir / 'effective_config.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
