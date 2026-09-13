import pandas as pd
import numpy as np

def generate_latex_tables(csv_path="experiments_summary-0.05.csv"):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Mapowanie nazw modeli
    model_map = {
        'yolov8m.pt': 'YOLOv8m',
        'yolov10m.pt': 'YOLOv10m',
        'yolov11m.pt': 'YOLOv11m',
        'yolov26m.pt': 'YOLOv26m',
        'rt-detr-l.pt': 'RT-DETR-L'
    }

    # Mapowanie nazw trackerów
    tracker_map = {
        'ByteTrack': 'ByteTrack',
        'BoT-SORT': 'BoT-SORT',
        'Deep_OC-SORT': 'Deep OC-SORT',
        'Hybrid-SORT': 'Hybrid-SORT',
        'BoostTrack++': 'BoostTrack++',
        'TrackTrack': 'TrackTrack'
    }

    # Podmiana nazw
    if 'Model' in df.columns:
        df['Detector'] = df['Model'].map(lambda x: model_map.get(str(x), str(x)))
    if 'Tracker' in df.columns:
        df['Tracker'] = df['Tracker'].map(lambda x: tracker_map.get(str(x), str(x)))

    # Przeliczenie MOTA i IDF1 na wartości procentowe (0-100%)
    if df['MOTA'].max() <= 1.0:
        df['MOTA'] = df['MOTA'] * 100.0
    if df['IDF1'].max() <= 1.0:
        df['IDF1'] = df['IDF1'] * 100.0

    # Agregacja: średnia dla metryk %, suma dla IDSW
    agg_dict = {
        'HOTA': 'mean',
        'MOTA': 'mean',
        'IDF1': 'mean',
        'AssA': 'mean',
        'DetA': 'mean',
        'IDSW': 'sum',
        'FPS': 'mean'
    }

    df_agg = df.groupby(['Detector', 'Tracker'], as_index=False).agg(agg_dict)

    detector_order = ['YOLOv8m', 'YOLOv10m', 'YOLOv11m', 'YOLOv26m', 'RT-DETR-L']
    tracker_order = ['ByteTrack', 'BoT-SORT', 'Deep OC-SORT', 'Hybrid-SORT', 'BoostTrack++', 'TrackTrack']

    df_agg['Detector'] = pd.Categorical(df_agg['Detector'], categories=detector_order, ordered=True)
    df_agg['Tracker'] = pd.Categorical(df_agg['Tracker'], categories=tracker_order, ordered=True)
    df_agg = df_agg.sort_values(['Detector', 'Tracker']).reset_index(drop=True)

    # WARIANT A: Tabela Pełna (30 wierszy)
    latex_a = []
    latex_a.append(r"\begin{table}[htbp]")
    latex_a.append(r"\centering")
    latex_a.append(r"\caption{Wyniki ewaluacji porównawczej kombinacji detektorów i algorytmów śledzenia na zbiorze MOT17 (zagregowane średnie z sekwencji MOT17-02 oraz MOT17-04; dla IDSW podano sumę).}")
    latex_a.append(r"\label{tab:mot17_grid_results_wariant_a}")
    latex_a.append(r"\small")
    latex_a.append(r"\begin{tabular}{llccccccc}")
    latex_a.append(r"\toprule")
    latex_a.append(r"\textbf{Detektor} & \textbf{Tracker} & \textbf{HOTA} [\%] & \textbf{MOTA} [\%] & \textbf{IDF1} [\%] & \textbf{AssA} [\%] & \textbf{DetA} [\%] & \textbf{IDSW} & \textbf{FPS} \\")
    latex_a.append(r"\midrule")

    for det in detector_order:
        sub_df = df_agg[df_agg['Detector'] == det]
        if sub_df.empty: continue
        first = True
        n_rows = len(sub_df)
        for idx, row in sub_df.iterrows():
            det_str = f"\\multirow{{{n_rows}}}{{*}}{{\\textbf{{{det}}}}}" if first else ""
            trk_str = str(row['Tracker'])
            line = f"{det_str} & {trk_str} & {row['HOTA']:.1f} & {row['MOTA']:.1f} & {row['IDF1']:.1f} & {row['AssA']:.1f} & {row['DetA']:.1f} & {int(row['IDSW'])} & {row['FPS']:.1f} \\\\"
            latex_a.append(line)
            first = False
        latex_a.append(r"\midrule")

    if latex_a[-1] == r"\midrule": latex_a[-1] = r"\bottomrule"
    latex_a.append(r"\end{tabular}")
    latex_a.append(r"\end{table}")

    # WARIANT B: Podsumowanie Liderów
    top_rows = []
    base_row = df_agg[(df_agg['Detector'] == 'YOLOv8m') & (df_agg['Tracker'] == 'ByteTrack')]
    if not base_row.empty:
        r = base_row.iloc[0].to_dict()
        r['Rola'] = 'Punkt odniesienia (Baseline)'
        top_rows.append(r)

    for det in detector_order:
        sub_df = df_agg[df_agg['Detector'] == det]
        if not sub_df.empty:
            best_det = sub_df.loc[sub_df['HOTA'].idxmax()].to_dict()
            best_det['Rola'] = f'Lider rodziny {det}'
            if not any(t['Detector'] == best_det['Detector'] and t['Tracker'] == best_det['Tracker'] and t['Rola'] == best_det['Rola'] for t in top_rows):
                top_rows.append(best_det)

    df_top = pd.DataFrame(top_rows)

    latex_b = []
    latex_b.append(r"\begin{table}[htbp]")
    latex_b.append(r"\centering")
    latex_b.append(r"\caption{Podsumowanie kluczowych wariantów i liderów wydajnościowych (Wariant B).}")
    latex_b.append(r"\label{tab:mot17_grid_results_wariant_b}")
    latex_b.append(r"\small")
    latex_b.append(r"\begin{tabular}{lllcccccc}")
    latex_b.append(r"\toprule")
    latex_b.append(r"\textbf{Rola / Kategoria} & \textbf{Detektor} & \textbf{Tracker} & \textbf{HOTA} [\%] & \textbf{MOTA} [\%] & \textbf{IDF1} [\%] & \textbf{IDSW} & \textbf{FPS} \\")
    latex_b.append(r"\midrule")

    for idx, row in df_top.iterrows():
        line = f"{row['Rola']} & {row['Detector']} & {row['Tracker']} & {row['HOTA']:.1f} & {row['MOTA']:.1f} & {row['IDF1']:.1f} & {int(row['IDSW'])} & {row['FPS']:.1f} \\\\"
        latex_b.append(line)

    latex_b.append(r"\bottomrule")
    latex_b.append(r"\end{tabular}")
    latex_b.append(r"\end{table}")

    with open("tabela_wariant_a-05.tex", "w") as f: f.write("\n".join(latex_a))
    with open("tabela_wariant_b-05.tex", "w") as f: f.write("\n".join(latex_b))
    print("Wygenerowano tabele LaTeX!")

if __name__ == "__main__":
    generate_latex_tables("experiments_summary-0.05.csv")