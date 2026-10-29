"""Ranking konfiguracji na zbiorze strojenia i parowanie ablacji Re-ID."""

from __future__ import annotations

import pytest

from src.experiment_runner import COMBINED
from src.protocol import ProtocolError
from src.selection import ablation_rows, ablation_table_tex, best_per_group, pair_reid_ablation, rank, summarize

SELECTION = {"metric": "HOTA", "aggregate": "mean_per_sequence", "tie_break": ["IDF1", "lower_conf"]}


def rows_for(sha, hota, *, idf1=(30.0, 30.0), seqs=("MOT17-02", "MOT17-04"), tracker="Hybrid-SORT",
             conf=0.05, reid="osnet", sha_no_reid=None, split="tuning", status="ok", idsw=(10, 20)):
    common = {
        "config_sha": sha,
        "config_sha_no_reid": sha_no_reid or f"{sha}-nr",
        "run_folder": f"tune__{sha}",
        "model": "yolov8m.pt",
        "tracker": tracker,
        "conf": f"{conf:.2f}",
        "reid": reid,
        "stage": "grid",
        "split": split,
        "status": status,
    }
    out = []
    for seq, h, i, s in zip(seqs, hota, idf1, idsw):
        out.append({**common, "seq": seq, "HOTA": str(h), "DetA": "20", "AssA": "40", "MOTA": "25", "IDF1": str(i), "IDSW": str(s)})
    out.append({**common, "seq": COMBINED, "HOTA": str(sum(hota) / len(hota)), "DetA": "20", "AssA": "40", "MOTA": "25", "IDF1": "30", "IDSW": "30"})
    return out


def test_best_mean_hota_wins(make_protocol):
    protocol = make_protocol()
    rows = rows_for("a", (30, 40)) + rows_for("b", (36, 36)) + rows_for("c", (22, 50.1))
    candidates, incomplete = summarize(rows, protocol, "tuning")
    assert not incomplete
    assert [c.config_sha for c in rank(candidates, SELECTION)] == ["c", "b", "a"]


def test_tie_broken_by_idf1_then_lower_conf(make_protocol):
    protocol = make_protocol()
    rows = (
        rows_for("hi_conf", (30, 40), conf=0.10, idf1=(40, 40))
        + rows_for("lo_conf", (30, 40), conf=0.05, idf1=(40, 40))
        + rows_for("low_idf1", (30, 40), conf=0.05, idf1=(10, 10))
    )
    ranked = rank(summarize(rows, protocol, "tuning")[0], SELECTION)
    assert [c.config_sha for c in ranked] == ["lo_conf", "hi_conf", "low_idf1"]


def test_incomplete_and_failed_runs_are_not_candidates(make_protocol):
    protocol = make_protocol()
    rows = rows_for("ok", (30, 30)) + rows_for("partial", (90,), seqs=("MOT17-02",)) + rows_for("failed", (99, 99), status="failed")
    candidates, incomplete = summarize(rows, protocol, "tuning")
    assert [c.config_sha for c in candidates] == ["ok"]
    assert len(incomplete) == 1 and "MOT17-04" in incomplete[0]


def test_final_eval_rows_never_enter_tuning_selection(make_protocol):
    protocol = make_protocol()
    rows = rows_for("t", (30, 30)) + rows_for("f", (99,), seqs=("MOT17-10",), split="final_eval")
    candidates, _ = summarize(rows, protocol, "tuning")
    assert [c.config_sha for c in candidates] == ["t"]


def test_leaked_sequence_in_tuning_results_raises(make_protocol):
    protocol = make_protocol()
    rows = rows_for("x", (30, 30), seqs=("MOT17-02", "MOT17-10"))
    with pytest.raises(ProtocolError, match="MOT17-10"):
        summarize(rows, protocol, "tuning")


def test_best_per_group_keeps_best_conf_per_pair(make_protocol):
    protocol = make_protocol()
    rows = rows_for("h05", (30, 30), conf=0.05) + rows_for("h25", (35, 35), conf=0.25) + rows_for("d05", (31, 31), tracker="Deep_OC-SORT")
    best = best_per_group(rank(summarize(rows, protocol, "tuning")[0], SELECTION), ("model", "tracker", "reid"))
    assert {(c.tracker, c.conf) for c in best} == {("Hybrid-SORT", 0.25), ("Deep_OC-SORT", 0.05)}


def test_ablation_pairs_only_identical_configs(make_protocol):
    protocol = make_protocol()
    rows = (
        rows_for("h_os", (32, 42), reid="osnet", sha_no_reid="H", idsw=(5, 5))
        + rows_for("h_no", (30, 40), reid="none", sha_no_reid="H", idsw=(8, 12))
        + rows_for("d_os", (31, 41), reid="osnet", sha_no_reid="D", tracker="Deep_OC-SORT")
        + rows_for("d_no_other_conf", (29, 39), reid="none", sha_no_reid="D2", tracker="Deep_OC-SORT", conf=0.10)
    )
    pairs = pair_reid_ablation(summarize(rows, protocol, "tuning")[0], "osnet")
    assert [(p.tracker, p.without.config_sha, p.with_reid.config_sha) for p in pairs] == [("Hybrid-SORT", "h_no", "h_os")]

    tex = ablation_table_tex(pairs, "zbiorze strojenia", "tab:x")
    assert "Hybrid-SORT & yolov8m & 0.05 & none" in tex

    mean_row = next(r for r in ablation_rows(pairs) if r["seq"] == "MEAN")
    assert mean_row["HOTA_none"] == 35.0
    assert mean_row["HOTA_osnet"] == 37.0
    assert mean_row["delta_HOTA"] == 2.0
    assert mean_row["delta_IDSW"] == -10
