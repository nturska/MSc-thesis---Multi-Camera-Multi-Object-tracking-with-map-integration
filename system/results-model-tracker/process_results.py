"""
Łączy wyniki grid-searchu (`experiments_summary-{conf}.csv`, patrz
`run_grid_experiments.py --conf-values`) i dla każdej kombinacji detektor+tracker
wybiera próg ufności detekcji dający najwyższą wartość HOTA.

Odtwarza metodologię i dane opisane w pracy jako tabela "Średnie wyniki dla sekwencji
MOT17-02-FRCNN i MOT17-04-FRCNN przy optymalnym progu confidence (wybranym według HOTA)".

Metryki procentowe (HOTA, MOTA, IDF1, AssA, DetA) są uśredniane po sekwencjach,
IDSW jest sumowane, FPS/czas inferencji są uśredniane -- osobno dla każdego progu conf,
a dopiero POTEM, dla każdej pary (detektor, tracker), wybierany jest wiersz o najwyższym HOTA.

NARZĘDZIE ARCHIWALNE: próg i para detektor–tracker są tu wybierane na tych samych
sekwencjach (MOT17-02 + MOT17-04), na których liczone są metryki, więc wartości są
obciążone procedurą wyboru i nie są wynikami końcowymi. Obciążenie nie jest jednakowe
dla wszystkich kombinacji (najsilniej zawyżony jest zwycięzca wyboru). Aktualny protokół:
run_tuning.py → run_reid_ablation.py → select_config.py → run_final_eval.py.

Użycie:
    python results-model-tracker/process_results.py
    python results-model-tracker/process_results.py --conf-values 0.05 0.1 0.25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

PCT_METRICS = ["HOTA", "MOTA", "IDF1", "AssA", "DetA"]
AGG = {
    "HOTA": "mean",
    "MOTA": "mean",
    "IDF1": "mean",
    "AssA": "mean",
    "DetA": "mean",
    "IDSW": "sum",
    "Avg_Inference_Time": "mean",
    "FPS": "mean",
}


def load_conf_csv(conf: float) -> pd.DataFrame | None:
    # Nazewnictwo plików zgodne z run_grid_experiments.py: "{conf}" bez dopełniania zerami
    # (0.1, nie 0.10) -- Python domyślnie tak formatuje float we f-stringu "{conf}".
    path = HERE / f"experiments_summary-{conf}.csv"
    if not path.exists():
        print(f"[UWAGA] Brak pliku: {path} -- pomijam próg conf={conf}")
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Status"] == "ok"].copy()
    if df.empty:
        print(f"[UWAGA] Plik {path} nie zawiera wierszy ze statusem 'ok'")
        return None
    for col in ("MOTA", "IDF1"):
        if df[col].max() <= 1.0:
            df[col] = df[col] * 100.0
    df["conf"] = conf
    return df


def build_optimal_table(conf_values: list[float]) -> pd.DataFrame:
    per_conf_aggregated = []
    for conf in conf_values:
        df = load_conf_csv(conf)
        if df is None:
            continue
        agg = df.groupby(["Model", "Tracker"], as_index=False).agg(AGG)
        agg["conf"] = conf
        per_conf_aggregated.append(agg)

    if not per_conf_aggregated:
        raise RuntimeError(
            "Brak jakichkolwiek danych wejściowych. Uruchom najpierw: "
            "python run_grid_experiments.py --conf-values " + " ".join(map(str, conf_values))
        )

    combined = pd.concat(per_conf_aggregated, ignore_index=True)

    idx = combined.groupby(["Model", "Tracker"])["HOTA"].idxmax()
    optimal = combined.loc[idx].sort_values(["Model", "Tracker"]).reset_index(drop=True)
    return optimal


def to_latex(df: pd.DataFrame) -> str:
    model_map = {
        "yolov8m.pt": "yolov8m",
        "yolov10m.pt": "yolov10m",
        "yolov11m.pt": "yolov11m",
        "yolov26m.pt": "yolov26m",
        "rt-detr-l.pt": "rt-detr-l",
    }
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(
        r"  \caption{Średnie wyniki dla sekwencji MOT17-02-FRCNN i MOT17-04-FRCNN przy "
        r"optymalnym progu confidence (wybranym według HOTA). Wartości HOTA, MOTA, IDF1, "
        r"AssA i DetA podano w procentach. IDSW podano jako sumę z dwóch sekwencji. "
        r"Wygenerowano automatycznie skryptem select\_optimal\_threshold.py.}"
    )
    lines.append(r"  \label{tab:optimal_tracker_detector_hota}")
    lines.append(r"  \resizebox{\textwidth}{!}{%")
    lines.append(r"    \begin{tabular}{llcrrrrrrrr}")
    lines.append(r"      \toprule")
    lines.append(
        r"      Detektor & Tracker & Conf & HOTA [\%] & MOTA [\%] & IDF1 [\%] & IDSW & "
        r"AssA [\%] & DetA [\%] & Czas [ms] & FPS \\"
    )
    lines.append(r"      \midrule")
    for model, group in df.groupby("Model", sort=False):
        n = len(group)
        for i, (_, row) in enumerate(group.iterrows()):
            det_str = f"\\multirow{{{n}}}{{*}}{{{model_map.get(model, model)}}}" if i == 0 else ""
            lines.append(
                f"      {det_str} & {row['Tracker']} & {row['conf']:.2f} & "
                f"{row['HOTA']:.2f} & {row['MOTA']:.2f} & {row['IDF1']:.2f} & "
                f"{int(row['IDSW'])} & {row['AssA']:.2f} & {row['DetA']:.2f} & "
                f"{row['Avg_Inference_Time']:.2f} & {row['FPS']:.2f} \\\\"
            )
        lines.append(r"      \midrule")
    if lines[-1] == r"      \midrule":
        lines[-1] = r"      \bottomrule"
    lines.append(r"    \end{tabular}%")
    lines.append(r"  }")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf-values", nargs="+", type=float, default=[0.05, 0.1, 0.25])
    parser.add_argument("--out-csv", default=str(HERE / "optimal_tracker_detector_hota.csv"))
    parser.add_argument("--out-tex", default=str(HERE / "optimal_tracker_detector_hota.tex"))
    args = parser.parse_args()

    optimal = build_optimal_table(args.conf_values)
    optimal.to_csv(args.out_csv, index=False)
    print(f"Zapisano CSV: {args.out_csv}")

    tex = to_latex(optimal)
    Path(args.out_tex).write_text(tex, encoding="utf-8")
    print(f"Zapisano LaTeX: {args.out_tex}")

    print()
    print(optimal.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())