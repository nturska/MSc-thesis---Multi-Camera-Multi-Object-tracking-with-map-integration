"""Raporty do pracy: czas etapów, opis sprzętu, odczyt tabel LaTeX."""

from __future__ import annotations

import pytest

from report_timing import summarize
from src.protocol import hardware_info
from verify_thesis_numbers import aggregate, num, table_rows


def test_timing_is_weighted_by_frame_count():
    entries = [
        {"frames": 100, "det_s": 1.0, "motion_s": 2.0, "sct_s": 1.0, "reid_s": 0.0},
        {"frames": 300, "det_s": 1.0, "motion_s": 2.0, "sct_s": 1.0, "reid_s": 0.0},
    ]
    s = summarize(entries)
    assert s["frames"] == 400
    assert s["proc_ms"] == pytest.approx(20.0)  # 8 s / 400 klatek, nie średnia z 40 i 13,3 ms
    assert s["proc_fps"] == pytest.approx(50.0)
    assert "read_ms" not in s


def test_timing_reports_read_time_when_recorded():
    s = summarize([{"frames": 10, "det_s": 0.1, "motion_s": 0.0, "sct_s": 0.0, "reid_s": 0.0, "read_s": 0.1}])
    assert s["read_ms"] == pytest.approx(10.0)
    assert s["fps_with_read"] == pytest.approx(50.0)


def test_hardware_info_has_basic_fields():
    info = hardware_info()
    assert {"hostname", "os", "cpu", "cpu_count", "ram_gb", "torch_device"} <= set(info)
    if info["torch_device"] == "cuda":
        assert {"gpu", "cuda"} <= set(info)


def test_table_rows_parse_multirow_and_comma_decimals():
    tex = r"""
\label{tab:x}
\begin{tabular}{llr}
\toprule
A & B & C \\
\midrule
\multirow{2}{*}{yolov8m} & TrackTrack & 0,05 \\
 & \textbf{BoT-SORT} & 41.78 \\
\bottomrule
\end{tabular}
"""
    rows = table_rows(tex, "tab:x")
    assert rows == [["yolov8m", "TrackTrack", "0,05"], ["", "BoT-SORT", "41.78"]]
    assert num(rows[0][2]) == 0.05 and num("+1.01") == 1.01


def test_aggregate_means_metrics_and_sums_idsw():
    seqs = [
        {"HOTA": 40, "DetA": 30, "AssA": 50, "MOTA": 35, "IDF1": 45, "IDSW": 10, "n_frames": 100, "proc_fps": 10},
        {"HOTA": 50, "DetA": 40, "AssA": 60, "MOTA": 45, "IDF1": 55, "IDSW": 20, "n_frames": 300, "proc_fps": 30},
    ]
    out = aggregate([{k: str(v) for k, v in s.items()} for s in seqs])
    assert out["HOTA"] == 45 and out["IDSW"] == 30
    assert out["Czas"] == pytest.approx(1000 * (10 + 10) / 400)
