"""Final reports: one workbook per MANUALLY VERIFIED model + one comparison workbook.

Only models whose own top 3 you checked are included:
    qwen3-0.6b  -> labels from reports/final_reports/manual_labels/jira_tickets_qwen_embedding.csv
    other model -> labels from reports/final_reports/manual_labels/verify_<key>.xlsx (pick + auto-filled)
A model with no filled verify sheet is skipped, so it is added automatically once you verify it.

    .venv/bin/python -m poc.final_reports                 # all verified models
    .venv/bin/python -m poc.final_reports --models qwen3-0.6b,bge-m3

Outputs (reports/final_reports/):
    jira_tickets_<model>_embedding.xlsx   Summary | Tickets (top 3 + Manual-Verification) | Thresholds
    raw_data/jira_tickets_<model>_embedding.csv   same rows as the Tickets sheet (plain CSV)
    raw_data/all_models_manual_verification.csv   every model's label + top 3 per ticket, side by side
    model_comparison.xlsx                 verified models side by side + decision
    summary.md                            the same in short text

No Jira calls - everything is read from the local database and the label files.
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

from notbug import db
from notbug.clean import clean_summary, clean_text
from notbug.config import PROJECT_ROOT, load_settings

from .compare_models import (LABELS_CSV, MODELS, TOP_K, ModelSpec, auc, best_by, confusion, load_labels,
                             load_model_labels, load_tickets, top_matches, vectors, verify_path)

log = logging.getLogger("final")

FINAL = PROJECT_ROOT / "reports" / "final_reports"
FILE_TAG = {"qwen3-0.6b": "qwen", "bge-m3": "bge_m3", "arctic-l-v2": "arctic_l_v2",
            "gte-large-v1.5": "gte_large_v1.5"}
GRID = [round(x, 2) for x in np.arange(0.50, 1.0001, 0.01)]
FOCUS = (0.70, 0.75, 0.76, 0.78, 0.80, 0.82, 0.85)   # rows shown in the comparison / summary
LABELS = ("Similar", "Not Similar")


def out_path(key: str) -> Path:
    return FINAL / f"jira_tickets_{FILE_TAG.get(key, key)}_embedding.xlsx"


# ----------------------------------------------------------------------------- labels

def qwen_notes() -> dict[str, str]:
    with LABELS_CSV.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    return {r["new_jira_id"]: " | ".join(v.strip() for k, v in r.items()
                                         if (not k or k == "notes") and v and v.strip()) for r in rows}


def verify_notes(key: str) -> dict[str, str]:
    from openpyxl import load_workbook
    wb = load_workbook(verify_path(key), data_only=True)
    ws = wb["To check"]
    hdr = [str(c.value or "").lower() for c in ws[1]]
    ni = hdr.index("notes")
    out = {r[0]: str(r[ni]).strip() for r in ws.iter_rows(min_row=2, values_only=True) if r[0] and r[ni]}
    for r in wb["Auto-filled"].iter_rows(min_row=2, values_only=True):
        if r[0]:
            out.setdefault(r[0], f"auto-filled: {r[2]}")
    return out


def model_labels(spec: ModelSpec, qwen_labels: dict[str, str]) -> tuple[dict[str, str], dict[str, str], str] | None:
    """(jira_id -> label incl. N/A/blank, notes, source) for a verified model; None if not verified yet."""
    if spec.from_db:
        return dict(qwen_labels), qwen_notes(), f"{LABELS_CSV.name} (Manual-Verification)"
    own = load_model_labels(spec.key)
    if not own:
        return None
    # tickets you skipped for Qwen (N/A / blank) stay skipped; the rest use this model's own check
    labels = {j: own.get(j, lab) if lab in LABELS else lab for j, lab in qwen_labels.items()}
    missing = [j for j, lab in qwen_labels.items() if lab in LABELS and j not in own]
    if missing:
        log.warning("%s: %d labelled tickets not checked in %s - using the Qwen label for: %s",
                    spec.key, len(missing), verify_path(spec.key).name, ", ".join(missing))
    return labels, verify_notes(spec.key), f"{verify_path(spec.key).name} ({spec.label} verification + auto-filled)"


# ----------------------------------------------------------------------------- metrics

def evaluate(scores: dict[str, float], truth: dict[str, bool]) -> dict:
    pos = [scores[j] for j, y in truth.items() if y]
    neg = [scores[j] for j, y in truth.items() if not y]
    table = [confusion(scores, truth, t) for t in GRID]
    table = [r for r in table if r["flagged"] > 0]
    bf1 = best_by(table, key=lambda r: (r["f1"], r["precision"]))
    hp = best_by(table, key=lambda r: (r["recall"], -r["threshold"]), cond=lambda r: r["precision"] >= 0.90)
    hr = best_by(table, key=lambda r: (r["precision"], r["threshold"]), cond=lambda r: r["recall"] >= 0.90)
    recommended: dict[float, str] = {}
    for name, r in (("high recall (recall >= 90%)", hr), ("best F1 (balanced)", bf1),
                    ("high precision (precision >= 90%)", hp)):
        if r:
            recommended[r["threshold"]] = " + ".join(filter(None, [recommended.get(r["threshold"]), name]))
    return dict(table=table, auc=auc(pos, neg), n=len(truth), pos=len(pos), neg=len(neg),
                mean_pos=float(np.mean(pos)), mean_neg=float(np.mean(neg)),
                best_f1=bf1, high_precision=hp, high_recall=hr, recommended=recommended)


# ----------------------------------------------------------------------------- workbooks

def _styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    return dict(
        hdr_fill=PatternFill("solid", fgColor="1F3864"), hdr_font=Font(bold=True, color="FFFFFF"),
        rec_fill=PatternFill("solid", fgColor="FFF2CC"), win_fill=PatternFill("solid", fgColor="E2EFDA"),
        sim_fill=PatternFill("solid", fgColor="E2EFDA"), not_fill=PatternFill("solid", fgColor="FCE4D6"),
        skip_fill=PatternFill("solid", fgColor="EDEDED"), bold=Font(bold=True), title=Font(bold=True, size=14),
        wrap=Alignment(wrap_text=True, vertical="top"), center=Alignment(horizontal="center", vertical="top"),
        thin=Border(bottom=Side(style="thin", color="BFBFBF")))


def _header(ws, row, names, widths=None, freeze=True):
    from openpyxl.styles import Alignment
    s = _styles()
    for i, n in enumerate(names, 1):
        c = ws.cell(row=row, column=i, value=n)
        c.fill, c.font, c.alignment = s["hdr_fill"], s["hdr_font"], Alignment(wrap_text=True, vertical="center")
        if widths:
            ws.column_dimensions[c.column_letter].width = widths[i - 1]
    ws.row_dimensions[row].height = 32
    if freeze:
        ws.freeze_panes = ws.cell(row=row + 1, column=2)


def _write_raw_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_combined_csv(evs: dict[str, dict], specs, newmap) -> Path:
    """One row per new ticket: every verified model's label, max similarity and top 3 side by side."""
    rows = []
    for j in sorted(newmap):
        r = {"new_jira_id": j, "new_summary": clean_summary(newmap[j]["summary"])}
        for k, e in evs.items():
            ms, name = e["res"][j], specs[k].label
            r[f"{name}: Manual-Verification"] = e["labels"].get(j, "")
            r[f"{name}: max_similarity"] = round(ms[0]["similarity"], 4)
            r[f"{name}: flagged @ {e['best_f1']['threshold']:.2f}"] = "Yes" if ms[0]["similarity"] >= e["best_f1"]["threshold"] else "No"
            r[f"{name}: top 3 (id - similarity - status)"] = " | ".join(
                f"{m['jira_id']} - {m['similarity']:.3f} - {m['status'] or '?'}" for m in ms)
        rows.append(r)
    p = FINAL / "raw_data" / "all_models_manual_verification.csv"
    _write_raw_csv(p, rows)
    return p


THR_COLS = [("threshold", "Threshold (max similarity >=)", "0.00"), ("flagged", "Flagged", None),
            ("tp", "TP (flagged + Similar)", None), ("fp", "FP (flagged + Not Similar)", None),
            ("fn", "FN (missed Similar)", None), ("tn", "TN (correctly not flagged)", None),
            ("precision", "Precision", "0.0%"), ("recall", "Recall", "0.0%"), ("f1", "F1", "0.000"),
            ("accuracy", "Accuracy", "0.0%")]


def _thr_rows(ws, start_row, rows, recommended=None):
    s = _styles()
    for i, r in enumerate(rows, start_row):
        for c, (key, _, fmt) in enumerate(THR_COLS, 1):
            cell = ws.cell(row=i, column=c, value=r[key])
            if fmt:
                cell.number_format = fmt
        if recommended and r["threshold"] in recommended:
            for c in range(1, len(THR_COLS) + 2):
                ws.cell(row=i, column=c).fill = s["rec_fill"]
            ws.cell(row=i, column=len(THR_COLS) + 1, value=recommended[r["threshold"]]).font = s["bold"]


def write_model_workbook(spec, res, newmap, labels, notes, source, ev, qwen_res) -> Path:
    from openpyxl import Workbook
    s = _styles()
    wb = Workbook()

    # ---- Summary
    ws = wb.active
    ws.title = "Summary"
    ws.column_dimensions["A"].width = 44
    ws.column_dimensions["B"].width = 60
    ws["A1"] = f"{spec.label} - manually verified results"
    ws["A1"].font = s["title"]
    n_all = len(newmap)
    n_skip = n_all - ev["n"]
    skip_na = sum(1 for j in newmap if labels.get(j) == "N/A")
    info = [
        ("Model", f"{spec.label} ({spec.hf_id})"),
        ("Labels from", source),
        ("Rule", "Similar = at least one of THIS model's top 3 is the same issue; N/A and blank are skipped"),
        ("New tickets (Oct-Dec)", n_all),
        ("Labelled (used)", ev["n"]),
        ("  Similar", ev["pos"]),
        ("  Not Similar", ev["neg"]),
        ("Skipped", f"{n_skip}  (N/A {skip_na}, blank {n_skip - skip_na})"),
        ("Found a real match in top 3 (hit@3)", f"{ev['pos']} / {ev['n']} = {ev['pos'] / ev['n']:.0%}"),
        ("AUC (how well max similarity separates Similar vs Not)", round(ev["auc"], 3)),
        ("Average max similarity - Similar / Not Similar", f"{ev['mean_pos']:.3f} / {ev['mean_neg']:.3f}"),
    ]
    for i, (k, v) in enumerate(info, 3):
        ws.cell(row=i, column=1, value=k).font = s["bold"]
        ws.cell(row=i, column=2, value=v).alignment = s["wrap"]
    r0 = len(info) + 5
    ws.cell(row=r0 - 1, column=1, value="Recommended thresholds (also highlighted in the Thresholds sheet)").font = s["bold"]
    _header(ws, r0, [c[1] for c in THR_COLS] + ["Use"], freeze=False)
    rec = [ev[k] for k in ("high_recall", "best_f1", "high_precision") if ev[k]]
    _thr_rows(ws, r0 + 1, rec, ev["recommended"])
    r1 = r0 + len(rec) + 3
    ws.cell(row=r1 - 1, column=1, value="Common thresholds").font = s["bold"]
    _header(ws, r1, [c[1] for c in THR_COLS], freeze=False)
    _thr_rows(ws, r1 + 1, [r for r in ev["table"] if r["threshold"] in FOCUS])
    for c in range(3, len(THR_COLS) + 2):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = 14

    # ---- Tickets
    t = wb.create_sheet("Tickets")
    cols = [("new_jira_id", 11), ("new_status (now)", 12), ("product", 16), ("new_summary", 36),
            ("new_description", 50), ("max_similarity", 10), ("top_matches (id - similarity - status)", 32),
            ("match summaries", 50), ("match_ids", 22), ("top1_status", 12), ("Not a bug in top 3", 9),
            ("gap top1-top2", 9), ("same IDs as Qwen top 3", 9), ("Manual-Verification", 14), ("notes", 40),
            (f"flagged @ best threshold {ev['best_f1']['threshold']:.2f}", 11), ("result @ best threshold", 22)]
    thr = ev["best_f1"]["threshold"]
    raw_rows = []
    _header(t, 1, [c for c, _ in cols], [w for _, w in cols])
    jb = load_settings().jira_base_url
    base = f"{jb}/browse/" if jb else ""   # link only - opening it is a normal browser read
    order = sorted(res, key=lambda j: -res[j][0]["similarity"])
    for i, j in enumerate(order, 2):
        n, ms = newmap[j], res[j]
        lab = labels.get(j, "")
        vals = [j, n["status"] or "", n["product"] or "", clean_summary(n["summary"]),
                clean_text(n["description"])[:900], round(ms[0]["similarity"], 4),
                "\n".join(f"{m['jira_id']} - {m['similarity']:.3f} - {m['status'] or '?'}" for m in ms),
                "\n".join(f"{k}. {m['jira_id']}: {clean_summary(m['summary'])}" for k, m in enumerate(ms, 1)),
                ", ".join(m["jira_id"] for m in ms), ms[0]["status"] or "",
                sum(1 for m in ms if (m["status"] or "").lower() == "not a bug"),
                round(ms[0]["similarity"] - ms[1]["similarity"], 4) if len(ms) > 1 else "",
                len({m["jira_id"] for m in ms} & {m["jira_id"] for m in qwen_res[j]}),
                lab, notes.get(j, "")]
        flagged = ms[0]["similarity"] >= thr
        result = ("" if lab not in LABELS else
                  "TP (flagged, Similar)" if flagged and lab == "Similar" else
                  "FP (flagged, Not Similar)" if flagged else
                  "FN (missed, Similar)" if lab == "Similar" else "TN (not flagged, Not Similar)")
        vals += ["Yes" if flagged else "No", result if lab in LABELS else f"skipped ({lab or 'blank'})"]
        raw_rows.append(dict(zip([c for c, _ in cols], vals)))
        for c, v in enumerate(vals, 1):
            t.cell(row=i, column=c, value=v).alignment = s["wrap"]
        if base:
            t.cell(row=i, column=1).hyperlink = base + j
        t.cell(row=i, column=6).number_format = "0.000"
        fill = s["sim_fill"] if lab == "Similar" else s["not_fill"] if lab == "Not Similar" else s["skip_fill"]
        t.cell(row=i, column=14).fill = fill
        t.row_dimensions[i].height = 60
    t.auto_filter.ref = f"A1:{t.cell(row=1, column=len(cols)).column_letter}{len(order) + 1}"
    _write_raw_csv(FINAL / "raw_data" / f"jira_tickets_{FILE_TAG.get(spec.key, spec.key)}_embedding.csv", raw_rows)

    # ---- Thresholds
    th = wb.create_sheet("Thresholds")
    _header(th, 1, [c[1] for c in THR_COLS] + ["Recommended"], [12] * len(THR_COLS) + [32])
    _thr_rows(th, 2, ev["table"], ev["recommended"])
    n = len(ev["table"]) + 3
    for k, line in enumerate([
        f"Computed on {ev['n']} labelled tickets ({ev['pos']} Similar / {ev['neg']} Not Similar). A ticket is flagged "
        "when its max similarity (top-1 score) >= threshold.",
        "Precision = TP / flagged.  Recall = TP / all Similar.  Accuracy = (TP + TN) / labelled.",
    ]):
        th.cell(row=n + k, column=1, value=line)

    FINAL.mkdir(parents=True, exist_ok=True)
    p = out_path(spec.key)
    wb.save(p)
    return p


def write_comparison(evs: dict[str, dict], specs: dict[str, ModelSpec], union_pos: set[str], truth_all,
                     scores_all) -> tuple[list[str], dict]:
    from openpyxl import Workbook
    s = _styles()
    keys = list(evs)
    # decision: (1) finds more real matches in top 3, (2) separates them better (AUC), (3) best F1
    def rank_key(k):
        e = evs[k]
        return (e["pos"] / e["n"], e["auc"], e["best_f1"]["f1"])
    ranked = sorted(keys, key=rank_key, reverse=True)

    # equal-volume: each model flags its N most confident tickets
    vols = (10, 15, 20, 25, 30)
    vol = {k: {v: sum(truth_all[k][j] for j in sorted(truth_all[k], key=lambda j: -scores_all[k][j])[:v])
               for v in vols} for k in keys}
    # recall against every ticket that has a known match (found by ANY verified model)
    union_rec = {}
    for k in keys:
        ev = evs[k]
        t = ev["best_f1"]["threshold"]
        union_rec[k] = sum(1 for j in union_pos if truth_all[k].get(j) and scores_all[k][j] >= t)

    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"
    ws["A1"] = "Embedding model comparison - each model scored on ITS OWN manually verified top 3"
    ws["A1"].font = s["title"]
    rows = [
        ("Labels from", lambda e, k: e["source"]),
        ("Labelled tickets", lambda e, k: e["n"]),
        ("Similar (real match in its top 3)", lambda e, k: e["pos"]),
        ("Not Similar", lambda e, k: e["neg"]),
        ("hit@3 = Similar / labelled", lambda e, k: e["pos"] / e["n"]),
        (f"Tickets with a known match (any model: {len(union_pos)}) - found in its top 3",
         lambda e, k: f"{sum(1 for j in union_pos if truth_all[k].get(j))} / {len(union_pos)}"),
        ("AUC (max similarity separates Similar vs Not)", lambda e, k: e["auc"]),
        ("Avg max similarity - Similar", lambda e, k: e["mean_pos"]),
        ("Avg max similarity - Not Similar", lambda e, k: e["mean_neg"]),
        ("Best-F1 threshold", lambda e, k: e["best_f1"]["threshold"]),
        ("  Flagged", lambda e, k: e["best_f1"]["flagged"]),
        ("  Precision", lambda e, k: e["best_f1"]["precision"]),
        ("  Recall", lambda e, k: e["best_f1"]["recall"]),
        ("  F1", lambda e, k: e["best_f1"]["f1"]),
        ("  Accuracy", lambda e, k: e["best_f1"]["accuracy"]),
        ("  Correct matches flagged (TP)", lambda e, k: e["best_f1"]["tp"]),
        ("High-precision threshold (precision >= 90%)",
         lambda e, k: e["high_precision"]["threshold"] if e["high_precision"] else "-"),
        ("  Recall there", lambda e, k: e["high_precision"]["recall"] if e["high_precision"] else "-"),
        ("  TP / flagged there", lambda e, k: f"{e['high_precision']['tp']} / {e['high_precision']['flagged']}"
         if e["high_precision"] else "-"),
        ("High-recall threshold (recall >= 90%)",
         lambda e, k: e["high_recall"]["threshold"] if e["high_recall"] else "-"),
        ("  Precision there", lambda e, k: e["high_recall"]["precision"] if e["high_recall"] else "-"),
        ("  TP / flagged there", lambda e, k: f"{e['high_recall']['tp']} / {e['high_recall']['flagged']}"
         if e["high_recall"] else "-"),
    ] + [(f"Similar among its {v} most confident tickets", (lambda v: lambda e, k: f"{vol[k][v]} / {v}")(v))
         for v in vols]
    pct_rows = {"hit@3 = Similar / labelled", "  Precision", "  Recall", "  Accuracy", "  Recall there",
                "  Precision there"}
    dec_rows = {"AUC (max similarity separates Similar vs Not)", "Avg max similarity - Similar",
                "Avg max similarity - Not Similar", "  F1"}
    thr_rows = {"Best-F1 threshold", "High-precision threshold (precision >= 90%)",
                "High-recall threshold (recall >= 90%)"}
    _header(ws, 3, ["Metric"] + [f"{i}. {specs[k].label}" + ("  (BEST)" if i == 1 else "")
                                 for i, k in enumerate(ranked, 1)], [52] + [30] * len(ranked), freeze=False)
    for i, (name, fn) in enumerate(rows, 4):
        ws.cell(row=i, column=1, value=name).font = s["bold"] if not name.startswith("  ") else None
        for c, k in enumerate(ranked, 2):
            cell = ws.cell(row=i, column=c, value=fn(evs[k], k))
            cell.alignment = s["wrap"]
            if name in pct_rows and isinstance(cell.value, float):
                cell.number_format = "0%"
            elif name in dec_rows:
                cell.number_format = "0.000"
            elif name in thr_rows and isinstance(cell.value, float):
                cell.number_format = "0.00"
            if c == 2:
                cell.fill = s["win_fill"]
    n = len(rows) + 5
    best, second = ranked[0], (ranked[1] if len(ranked) > 1 else None)
    notes = [f"DECISION: {specs[best].label}"]
    if second:
        eb, es = evs[best], evs[second]
        cmp = "better" if eb["auc"] > es["auc"] + 0.01 else "worse" if eb["auc"] < es["auc"] - 0.01 else \
            "about the same"
        notes.append(
            f"{specs[best].label} finds a real match in its top 3 for {eb['pos']}/{eb['n']} tickets vs "
            f"{es['pos']}/{es['n']} for {specs[second].label}. At its best-F1 threshold it flags "
            f"{eb['best_f1']['tp']} correct matches ({eb['best_f1']['precision']:.0%} precision) vs "
            f"{es['best_f1']['tp']} ({es['best_f1']['precision']:.0%}). Score separation (AUC) is {cmp}: "
            f"{eb['auc']:.3f} vs {es['auc']:.3f}.")
    notes += [
        "Ranking: (1) hit@3 - how often its top 3 contains the same issue, (2) AUC, (3) best F1.",
        "Each model has its own similarity scale (BGE-M3 runs higher than Qwen), so use each model's OWN threshold.",
        "Recall here = TP / that model's own Similar count. The 'known match' row uses one common denominator: "
        "tickets where ANY verified model found the same issue.",
    ]
    for i, line in enumerate(notes, n):
        ws.cell(row=i, column=1, value=line).alignment = s["wrap"]
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=1 + len(ranked))
        ws.row_dimensions[i].height = 30
    ws.cell(row=n, column=1).font = s["title"]

    # thresholds side by side
    side = wb.create_sheet("Thresholds side by side")
    names = ["Threshold"]
    for k in ranked:
        names += [f"{specs[k].label}: {x}" for x in ("flagged", "TP", "FP", "precision", "recall", "F1", "accuracy")]
    _header(side, 1, names, [10] + [11] * (len(names) - 1))
    by_t = {k: {r["threshold"]: r for r in evs[k]["table"]} for k in ranked}
    ts = sorted({t for k in ranked for t in by_t[k]})
    for i, t in enumerate(ts, 2):
        side.cell(row=i, column=1, value=t).number_format = "0.00"
        c = 2
        for k in ranked:
            r = by_t[k].get(t)
            for key, fmt in (("flagged", None), ("tp", None), ("fp", None), ("precision", "0%"), ("recall", "0%"),
                             ("f1", "0.000"), ("accuracy", "0%")):
                cell = side.cell(row=i, column=c, value=r[key] if r else None)
                if fmt:
                    cell.number_format = fmt
                if r and t in evs[k]["recommended"]:
                    cell.fill = s["rec_fill"]
                c += 1

    # per ticket
    p = wb.create_sheet("Per ticket")
    names = ["new_jira_id"]
    for k in ranked:
        names += [f"{specs[k].label}: label", f"{specs[k].label}: max sim", f"{specs[k].label}: top 3"]
    _header(p, 1, names, [12] + [12, 10, 32] * len(ranked))
    ids = sorted(next(iter(evs.values()))["res"], key=lambda j: j)
    for i, j in enumerate(ids, 2):
        p.cell(row=i, column=1, value=j)
        c = 2
        for k in ranked:
            e = evs[k]
            lab = e["labels"].get(j, "")
            ms = e["res"][j]
            cell = p.cell(row=i, column=c, value=lab)
            cell.fill = s["sim_fill"] if lab == "Similar" else s["not_fill"] if lab == "Not Similar" else s["skip_fill"]
            p.cell(row=i, column=c + 1, value=round(ms[0]["similarity"], 4)).number_format = "0.000"
            p.cell(row=i, column=c + 2, value="\n".join(
                f"{m['jira_id']} - {m['similarity']:.3f} - {m['status'] or '?'}" for m in ms)).alignment = s["wrap"]
            c += 3
        p.row_dimensions[i].height = 45

    wb.save(FINAL / "model_comparison.xlsx")
    return ranked, vol


def write_markdown(evs, specs, ranked, union_pos, truth_all) -> str:
    L = ["# Final results - manually verified models", "",
         "Each model is scored on its **own** top 3, checked by hand. N/A and blank are skipped.", "",
         "| Rank | Model | Labelled | Similar | hit@3 | AUC | Best-F1 thr | Precision | Recall | F1 | Accuracy |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(ranked, 1):
        e, b = evs[k], evs[k]["best_f1"]
        L.append(f"| {i} | {specs[k].label} | {e['n']} | {e['pos']} | {e['pos'] / e['n']:.0%} | {e['auc']:.3f} | "
                 f"{b['threshold']:.2f} | {b['precision']:.0%} | {b['recall']:.0%} | {b['f1']:.2f} | "
                 f"{b['accuracy']:.0%} |")
    for k in ranked:
        e = evs[k]
        L += ["", f"## {specs[k].label} - thresholds", "",
              "| Threshold | Flagged | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy | |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        shown = sorted(set(FOCUS) | set(e["recommended"]))
        for r in e["table"]:
            if r["threshold"] in shown:
                L.append(f"| {r['threshold']:.2f} | {r['flagged']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
                         f"{r['precision']:.0%} | {r['recall']:.0%} | {r['f1']:.2f} | {r['accuracy']:.0%} | "
                         f"{e['recommended'].get(r['threshold'], '')} |")
    L += ["", f"Tickets with a known match (found by any verified model): {len(union_pos)}; "
          + ", ".join(f"{specs[k].label} has it in top 3 for {sum(1 for j in union_pos if truth_all[k].get(j))}"
                      for k in ranked), "", f"**Decision: {specs[ranked[0]].label}**"]
    text = "\n".join(L) + "\n"
    (FINAL / "summary.md").write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------------- main

def build(keys: list[str]) -> None:
    settings = load_settings()
    conn = db.connect(settings.database_url)
    hist, new = load_tickets(conn)
    conn.close()
    newmap = {n["jira_id"]: n for n in new}
    qwen_labels, _ = load_labels()

    results = {}
    for k in dict.fromkeys(["qwen3-0.6b", *keys]):
        v = vectors(MODELS[k], hist, new)
        if v is None:
            log.warning("%s: embeddings not available - skipped", k)
            continue
        results[k] = top_matches(v[0], v[1], hist, new, TOP_K)

    evs, truth_all, scores_all = {}, {}, {}
    for k in keys:
        spec = MODELS[k]
        if k not in results:
            continue
        got = model_labels(spec, qwen_labels)
        if got is None:
            log.info("%s: not manually verified yet (no filled %s) - not in final reports", k, verify_path(k).name)
            continue
        labels, notes, source = got
        truth = {j: lab == "Similar" for j, lab in labels.items() if lab in LABELS and j in newmap}
        scores = {j: results[k][j][0]["similarity"] for j in results[k]}
        ev = evaluate(scores, truth)
        ev.update(source=source, labels=labels, res=results[k])
        p = write_model_workbook(spec, results[k], newmap, labels, notes, source, ev, results["qwen3-0.6b"])
        log.info("%s -> %s", spec.label, p.relative_to(PROJECT_ROOT))
        evs[k], truth_all[k], scores_all[k] = ev, truth, scores

    if not evs:
        raise SystemExit("no verified model")
    union_pos = {j for k in evs for j, y in truth_all[k].items() if y}
    ranked, _ = write_comparison(evs, MODELS, union_pos, truth_all, scores_all)
    write_combined_csv({k: evs[k] for k in ranked}, MODELS, newmap)
    print(write_markdown(evs, MODELS, ranked, union_pos, truth_all))
    log.info("written to %s", FINAL.relative_to(PROJECT_ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="poc.final_reports")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="comma-separated keys (only manually verified ones are written): " + ", ".join(MODELS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    build([k.strip() for k in args.models.split(",") if k.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
