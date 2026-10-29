"""
Agregacja wyników per sekwencja, ranking konfiguracji według reguły z protokołu
oraz parowanie przebiegów ablacji Re-ID (ten sam tracker: none vs ekstraktor).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from src.experiment_runner import COMBINED
from src.protocol import Protocol, ProtocolError

MEAN_METRICS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1"]
SUM_METRICS = ["IDSW"]


@dataclass
class CandidateSummary:
    config_sha: str
    config_sha_no_reid: str
    run_folder: str
    model: str
    tracker: str
    conf: float
    reid: str
    stage: str
    per_seq: dict[str, dict[str, float]]
    combined: dict[str, float] = field(default_factory=dict)

    def mean(self, metric: str) -> float:
        return mean(float(m[metric]) for m in self.per_seq.values())

    def total(self, metric: str) -> float:
        return sum(float(m[metric]) for m in self.per_seq.values())

    def aggregate(self) -> dict[str, float]:
        out = {f"mean_{m}": round(self.mean(m), 4) for m in MEAN_METRICS}
        out.update({f"sum_{m}": int(self.total(m)) for m in SUM_METRICS})
        return out


def _as_float(value: str | float | int | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def summarize(rows: list[dict[str, str]], protocol: Protocol, split: str) -> tuple[list[CandidateSummary], list[str]]:
    """
    Grupuje udane wiersze danego zbioru po config_sha.
    Zwraca (kandydaci z kompletem sekwencji, opisy kandydatów niekompletnych).
    Wiersz z sekwencją spoza zbioru przerywa działanie — to oznaczałoby wyciek.
    """
    seqs = protocol.sequences(split)
    ok_rows = [r for r in rows if r.get("split") == split and r.get("status") == "ok"]
    leaked = sorted({r["seq"] for r in ok_rows if r["seq"] != COMBINED and r["seq"] not in seqs})
    if leaked:
        raise ProtocolError(f"Wyniki zbioru '{split}' zawierają sekwencje spoza tego zbioru: {leaked}")

    groups: dict[str, list[dict[str, str]]] = {}
    for r in ok_rows:
        groups.setdefault(r["config_sha"], []).append(r)

    complete: list[CandidateSummary] = []
    incomplete: list[str] = []
    for sha, group in groups.items():
        by_seq = {r["seq"]: r for r in group}
        missing = [s for s in seqs if s not in by_seq]
        first = group[0]
        if missing:
            incomplete.append(f"{first['run_folder']}: brak {missing}")
            continue
        per_seq = {
            s: {k: v for k, v in ((m, _as_float(by_seq[s].get(m))) for m in [*MEAN_METRICS, *SUM_METRICS]) if v is not None}
            for s in seqs
        }
        combined_row = by_seq.get(COMBINED, {})
        combined = {m: v for m, v in ((m, _as_float(combined_row.get(m))) for m in [*MEAN_METRICS, *SUM_METRICS]) if v is not None}
        complete.append(CandidateSummary(
            config_sha=sha,
            config_sha_no_reid=first["config_sha_no_reid"],
            run_folder=first["run_folder"],
            model=first["model"],
            tracker=first["tracker"],
            conf=float(first["conf"]),
            reid=first["reid"],
            stage=first["stage"],
            per_seq=per_seq,
            combined=combined,
        ))
    return complete, incomplete


def rank(candidates: list[CandidateSummary], selection: dict[str, Any]) -> list[CandidateSummary]:
    """Sortuje malejąco wg selection.metric (średnia po sekwencjach), potem tie_break."""
    metric = selection.get("metric", "HOTA")
    if selection.get("aggregate", "mean_per_sequence") != "mean_per_sequence":
        raise ProtocolError(f"Nieobsługiwana agregacja: {selection.get('aggregate')}")
    tie_break = list(selection.get("tie_break", []))

    def key(c: CandidateSummary) -> tuple:
        parts: list[Any] = [-c.mean(metric)]
        for tb in tie_break:
            if tb == "lower_conf":
                parts.append(c.conf)
            else:
                parts.append(-c.mean(tb))
        parts.append(c.config_sha)
        return tuple(parts)

    return sorted(candidates, key=key)


def best_per_group(ranked: list[CandidateSummary], group_by: tuple[str, ...]) -> list[CandidateSummary]:
    """Pierwszy (najlepszy) kandydat w każdej grupie, w kolejności rankingu."""
    seen: set[tuple] = set()
    out: list[CandidateSummary] = []
    for c in ranked:
        k = tuple(getattr(c, g) for g in group_by)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# Ablacja Re-ID
# ---------------------------------------------------------------------------

@dataclass
class AblationPair:
    model: str
    tracker: str
    conf: float
    extractor: str
    without: CandidateSummary
    with_reid: CandidateSummary


def pair_reid_ablation(candidates: list[CandidateSummary], extractor: str) -> list[AblationPair]:
    """
    Paruje przebiegi none ↔ extractor o identycznym config_sha_no_reid
    (identyczny detektor, conf, tracker i wszystkie parametry poza sekcją reid).
    """
    by_key: dict[str, dict[str, CandidateSummary]] = {}
    for c in candidates:
        by_key.setdefault(c.config_sha_no_reid, {})[c.reid] = c
    pairs: list[AblationPair] = []
    for variants in by_key.values():
        if "none" in variants and extractor in variants:
            a, b = variants["none"], variants[extractor]
            pairs.append(AblationPair(model=a.model, tracker=a.tracker, conf=a.conf, extractor=extractor, without=a, with_reid=b))
    return sorted(pairs, key=lambda p: (p.tracker, p.model, p.conf))


def ablation_rows(pairs: list[AblationPair]) -> list[dict[str, Any]]:
    """Wiersze per sekwencja + MEAN + COMBINED: wartości bez/z Re-ID i różnica."""
    rows: list[dict[str, Any]] = []
    metrics = [*MEAN_METRICS, *SUM_METRICS]
    for p in pairs:
        views: list[tuple[str, dict[str, float], dict[str, float]]] = [
            (s, p.without.per_seq[s], p.with_reid.per_seq[s]) for s in p.without.per_seq
        ]
        views.append((
            "MEAN",
            {m: (p.without.total(m) if m in SUM_METRICS else p.without.mean(m)) for m in metrics},
            {m: (p.with_reid.total(m) if m in SUM_METRICS else p.with_reid.mean(m)) for m in metrics},
        ))
        if p.without.combined and p.with_reid.combined:
            views.append((COMBINED, p.without.combined, p.with_reid.combined))
        for seq, a, b in views:
            row: dict[str, Any] = {
                "model": p.model,
                "tracker": p.tracker,
                "conf": f"{p.conf:.2f}",
                "extractor": p.extractor,
                "seq": seq,
            }
            for m in metrics:
                if m in a and m in b:
                    row[f"{m}_none"] = round(a[m], 3)
                    row[f"{m}_{p.extractor}"] = round(b[m], 3)
                    row[f"delta_{m}"] = round(b[m] - a[m], 3)
            row["config_sha_none"] = p.without.config_sha
            row[f"config_sha_{p.extractor}"] = p.with_reid.config_sha
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def _model_label(model: str) -> str:
    return model.removesuffix(".pt")


def tuning_table_tex(best: list[CandidateSummary], seqs: list[str], label: str = "tab:strojenie_detektor_tracker") -> str:
    seq_list = ", ".join(seqs)
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Wyniki strojenia: średnie wartości metryk na zbiorze strojenia (" + seq_list + r") "
        r"dla progu ufności wybranego osobno dla każdej pary detektor--tracker według HOTA. "
        r"Wartości są obciążone optymistycznie przez procedurę wyboru i~nie stanowią wyników końcowych. "
        r"HOTA, MOTA, IDF1, AssA i~DetA w~procentach; IDSW -- suma z~sekwencji.}",
        rf"  \label{{{label}}}",
        r"  \resizebox{\textwidth}{!}{%",
        r"    \begin{tabular}{lllcrrrrrr}",
        r"      \toprule",
        r"      Detektor & Tracker & Re-ID & Conf & HOTA & MOTA & IDF1 & IDSW & AssA & DetA \\",
        r"      \midrule",
    ]
    for c in sorted(best, key=lambda c: (c.model, c.tracker, c.reid)):
        lines.append(
            f"      {_tex(_model_label(c.model))} & {_tex(c.tracker)} & {_tex(c.reid)} & {c.conf:.2f} & "
            f"{c.mean('HOTA'):.2f} & {c.mean('MOTA'):.2f} & {c.mean('IDF1'):.2f} & {int(c.total('IDSW'))} & "
            f"{c.mean('AssA'):.2f} & {c.mean('DetA'):.2f} \\\\"
        )
    lines += [r"      \bottomrule", r"    \end{tabular}%", r"  }", r"\end{table}"]
    return "\n".join(lines)


def ablation_table_tex(pairs: list[AblationPair], split_label: str, label: str) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Ablacja Re-ID na " + split_label + r": dla każdego trackera ten sam detektor i~próg ufności "
        r"(najlepsze dla tego trackera na zbiorze strojenia); zmienia się wyłącznie ekstraktor cech. "
        r"Średnie po sekwencjach (IDSW -- suma); $\Delta$ -- różnica wariantu z~Re-ID względem wariantu bez Re-ID.}",
        rf"  \label{{{label}}}",
        r"  \begin{tabular}{llclrrrrrr}",
        r"    \toprule",
        r"    Tracker & Detektor & Conf & Re-ID & HOTA & AssA & DetA & MOTA & IDF1 & IDSW \\",
        r"    \midrule",
    ]
    for p in pairs:
        a, b = p.without, p.with_reid
        detector = _tex(Path(a.model).stem)
        for name, c in (("none", a), (p.extractor, b)):
            lines.append(
                f"    {_tex(p.tracker)} & {detector} & {c.conf:.2f} & {_tex(name)} & {c.mean('HOTA'):.2f} & {c.mean('AssA'):.2f} & "
                f"{c.mean('DetA'):.2f} & {c.mean('MOTA'):.2f} & {c.mean('IDF1'):.2f} & {int(c.total('IDSW'))} \\\\"
            )
        lines.append(
            f"    & & & $\\Delta$ & {b.mean('HOTA') - a.mean('HOTA'):+.2f} & {b.mean('AssA') - a.mean('AssA'):+.2f} & "
            f"{b.mean('DetA') - a.mean('DetA'):+.2f} & {b.mean('MOTA') - a.mean('MOTA'):+.2f} & "
            f"{b.mean('IDF1') - a.mean('IDF1'):+.2f} & {int(b.total('IDSW') - a.total('IDSW')):+d} \\\\"
        )
        lines.append(r"    \midrule")
    if lines[-1].endswith(r"\midrule"):
        lines[-1] = r"    \bottomrule"
    lines += [r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def final_table_tex(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"  \begin{tabular}{lrrrrrr}",
        r"    \toprule",
        r"    Sekwencja & HOTA & DetA & AssA & MOTA & IDF1 & IDSW \\",
        r"    \midrule",
    ]
    for r in rows:
        if r["seq"] == COMBINED:
            lines.append(r"    \midrule")
        lines.append(
            f"    {r['seq']} & {float(r['HOTA']):.2f} & {float(r['DetA']):.2f} & {float(r['AssA']):.2f} & "
            f"{float(r['MOTA']):.2f} & {float(r['IDF1']):.2f} & {int(float(r['IDSW']))} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)
