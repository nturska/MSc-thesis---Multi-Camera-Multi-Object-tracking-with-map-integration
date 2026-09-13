"""Weryfikacja ładowania publicznych wag OSNet-x1.0 do lokalnej reimplementacji."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

SYSTEM_DIR = Path(__file__).resolve().parents[1]
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from reid_eval.backbones.osnet import load_osnet_x1_0_weights

WEIGHTS_PATH = SYSTEM_DIR / "models" / "reid" / "osnet_x1_0_msmt17.pt"


def _run_load_and_report() -> None:
    if not WEIGHTS_PATH.is_file():
        print(f"Pomijam: brak pliku wag {WEIGHTS_PATH}")
        return
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_osnet_x1_0_weights(str(WEIGHTS_PATH), num_classes=1)


try:
    import pytest
except ImportError:  # pozwala uruchomić plik bez pytest: python tests/test_osnet_weights_loading.py
    pytest = None  # type: ignore[assignment]


if pytest is not None:

    @pytest.mark.skipif(
        not WEIGHTS_PATH.is_file(),
        reason=f"Brak wag OSNet: {WEIGHTS_PATH}",
    )
    def test_load_osnet_x1_0_weights_match_ratio(caplog):
        with caplog.at_level(logging.INFO, logger="reid_eval.backbones.osnet"):
            model = load_osnet_x1_0_weights(str(WEIGHTS_PATH), num_classes=1)

        assert model is not None
        match_logs = [r.message for r in caplog.records if "OSNet: załadowano" in r.message]
        assert match_logs, "Oczekiwano logu z procentem dopasowania wag"
        print(match_logs[-1])


if __name__ == "__main__":
    _run_load_and_report()
