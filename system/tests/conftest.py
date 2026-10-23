import sys
from pathlib import Path

import pytest

SYSTEM_DIR = Path(__file__).resolve().parents[1]
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

PROTOCOL_TEMPLATE = """
version: 1
dataset: mot17
data_root: {data_root}
split_dir: train
folder_suffix: FRCNN
expected_frames: {{MOT17-02: 4, MOT17-04: 4, MOT17-10: 4}}
splits:
  tuning: {tuning}
  final_eval: {final_eval}
tuning_grid:
  models: [yolov8m.pt]
  trackers: [Hybrid-SORT]
  conf_values: [0.05, 0.10]
  reid: [osnet]
reid_ablation: {{trackers: [Hybrid-SORT], extractor: osnet}}
selection: {{metric: HOTA, aggregate: mean_per_sequence, tie_break: [IDF1, lower_conf]}}
"""


@pytest.fixture
def make_protocol(tmp_path):
    """Tworzy mały protocol.yaml (strojenie: 02, 04; ewaluacja: 10) w katalogu tymczasowym."""
    from src.protocol import load_protocol

    def _make(tuning=("MOT17-02", "MOT17-04"), final_eval=("MOT17-10",), name="protocol.yaml"):
        path = tmp_path / name
        path.write_text(
            PROTOCOL_TEMPLATE.format(
                data_root=tmp_path / "MOT17",
                tuning="[" + ", ".join(tuning) + "]",
                final_eval="[" + ", ".join(final_eval) + "]",
            ),
            encoding="utf-8",
        )
        return load_protocol(path)

    return _make
