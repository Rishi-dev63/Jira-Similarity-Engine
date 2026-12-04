"""Excel workbook for manually reviewing new tickets against their top historical matches.

Sheets
  How to use     - instructions
  Review         - ONE row per new ticket: its current status, max similarity, top matches with
                   similarity + historical status, and a single dropdown "same_issue_match"
                   (one of the top IDs, or None). This is the only input.
  Match details  - one row per (new ticket, match) with full cleaned descriptions, for reading only
  Threshold      - for each cut-off: coverage, precision@1, hit@3, missed, risky matches (formulas)
  Summary        - headline numbers (formulas)
All metric cells are live formulas, so they update as the dropdown is filled in.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .clean import clean_summary, clean_text

DESC_LIMIT_REVIEW = 900
DESC_LIMIT_DETAILS = 1500
THRESHOLDS = [round(0.50 + 0.025 * i, 3) for i in range(17)]  # 0.500 .. 0.900
NONE_CHOICE = "None"
OPEN_STATUSES = ("To Do", "In Progress", "Unblocked", "Unable to Reproduce")
REAL_BUG_STATUS = "Permanent Fix Needed"

HEADER_FILL = PatternFill("solid", fgColor="1F3864")
HEADER_FONT = Font(bold=True, color="FFFFFF")
FILL_NOT_A_BUG = PatternFill("solid", fgColor="E8F0FB")
FILL_REAL_BUG = PatternFill("solid", fgColor="FCEBD5")
FILL_OPEN = PatternFill("solid", fgColor="F0F0F0")
FILL_OTHER = PatternFill("solid", fgColor="FFFFFF")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
ALERT_FILL = PatternFill("solid", fgColor="F8CBAD")
CALC_FONT = Font(color="5B6475", italic=True)
THIN = Side(style="thin", color="C9D3E3")
WRAP_TOP = Alignment(wrap_text=True, vertical="top")
LINK_FONT = Font(color="0563C1", underline="single")

# Review sheet layout (one row per new ticket)
REVIEW_COLUMNS = [
    ("new_jira_id", 12),
    ("new_status (now)", 13),
    ("product", 15),
    ("new_summary", 32),
    ("new_description", 52),
    ("max_similarity", 10),
    ("above threshold", 10),
    ("top_matches (id - similarity - status)", 34),
    ("match summaries", 52),
    ("top1_status", 13),
    ("Not a bug in top 3", 9),
    ("gap top1-top2", 9),
    ("same_issue_match (pick)", 14),
    ("notes", 24),
    ("matched_rank", 8),
    ("picked_match_status", 13),
    ("outcome_check", 15),
    ("hit@1", 6),
    ("hit@3", 6),
]
STATIC_COLUMNS = 14  # A..N are values/inputs; the rest are formulas
RC = {name: get_column_letter(i) for i, (name, _) in enumerate(REVIEW_COLUMNS, 1)}
C_STATUS, C_SIM, C_TOP1 = RC["new_status (now)"], RC["max_similarity"], RC["top1_status"]
C_PICK, C_RANK, C_PSTAT = RC["same_issue_match (pick)"], RC["matched_rank"], RC["picked_match_status"]
C_OUT, C_H1, C_H3 = RC["outcome_check"], RC["hit@1"], RC["hit@3"]


def _short(text: str | None, limit: int) -> str:
    t = clean_text(text)
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0] + " …"


def _header(ws, headers: list[tuple[str, int]], freeze: str = "B2") -> None:
    for i, (name, width) in enumerate(headers, 1):
        c = ws.cell(row=1, column=i, value=name)
        c.fill, c.font = HEADER_FILL, HEADER_FONT
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = freeze


def _link(cell, url: str | None) -> None:
    if url:
        cell.hyperlink = url
        cell.font = LINK_FONT


def _xl(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def _fill_for(status: str | None, not_a_bug_status: str) -> PatternFill:
    st = (status or "").lower()
    if st == not_a_bug_status.lower():
        return FILL_NOT_A_BUG
    if st == REAL_BUG_STATUS.lower():
        return FILL_REAL_BUG
    if st in {s.lower() for s in OPEN_STATUSES}:
        return FILL_OPEN
    return FILL_OTHER


def _sort_key(t: dict[str, Any]):
    top = t["matches"][0]["similarity"] if t["matches"] else 0.0
    return (-top, t["jira_id"])


def write_eval_workbook(
    tickets: list[dict[str, Any]], out_path: Path, base_url: str | None, top_k: int, meta: dict[str, Any],
    not_a_bug_status: str = "Not a bug",
) -> Path:
    tickets = sorted(tickets, key=_sort_key)  # highest max similarity first
    threshold, strong = meta.get("threshold"), meta.get("strong_threshold")
    browse = (lambda key: f"{base_url}/browse/{key}") if base_url else (lambda key: None)
    nab = not_a_bug_status

    wb = Workbook()
    _how_to(wb.active, meta, top_k, nab)
    review = wb.create_sheet("Review")
    details = wb.create_sheet("Match details")
    thr = wb.create_sheet("Threshold")
    summ = wb.create_sheet("Summary")

    # ---------------- Review (one row per ticket) ----------------
    _header(review, REVIEW_COLUMNS, freeze="B2")
    csv_rows: list[list[Any]] = []
    for idx, t in enumerate(tickets):
        r = idx + 2
        ms = t["matches"]
        ids = [m["match_jira_id"] for m in ms]
        statuses = [m["status"] or "" for m in ms]
        top = ms[0]["similarity"] if ms else None
        gap = (ms[0]["similarity"] - ms[1]["similarity"]) if len(ms) > 1 else None
        top_list = "\n".join(f"{m['match_jira_id']} - {m['similarity']:.3f} - {m['status'] or '?'}" for m in ms)
        summaries = "\n".join(f"{m['rank']}. {m['match_jira_id']}: {clean_summary(m['summary'])}" for m in ms)
        values = [
            t["jira_id"], t["status"] or "", t["product"] or "", clean_summary(t["summary"]),
            _short(t["description"], DESC_LIMIT_REVIEW), round(top, 4) if top is not None else None,
            ("" if threshold is None or top is None else
             "strong" if strong is not None and top >= strong else "yes" if top >= threshold else "no"),
            top_list, summaries, statuses[0] if statuses else "",
            sum(1 for s in statuses if s.lower() == nab.lower()),
            round(gap, 4) if gap is not None else None, None, None,
        ]
        csv_rows.append(values + [", ".join(ids)])
        fill = _fill_for(t["status"], nab)
        for c_idx, v in enumerate(values, 1):
            cell = review.cell(row=r, column=c_idx, value=v)
            cell.alignment, cell.fill = WRAP_TOP, fill
            cell.border = Border(top=THIN)

        # calculated columns
        pick, rank, pstat, status = f"{C_PICK}{r}", f"{C_RANK}{r}", f"{C_PSTAT}{r}", f"{C_STATUS}{r}"
        rank_formula = "".join(f'IF({pick}={_xl(mid)},{i},' for i, mid in enumerate(ids, 1)) + "0" + ")" * len(ids)
        review[rank] = f'=IF({pick}="","",IF({pick}="{NONE_CHOICE}",0,{rank_formula}))'
        review[pstat] = (f'=IF(OR({rank}="",{rank}=0),"",CHOOSE({rank},{",".join(_xl(s) for s in statuses)}))'
                         if statuses else '=""')
        open_test = ",".join(f"{status}={_xl(s)}" for s in OPEN_STATUSES)
        review[f"{C_OUT}{r}"] = (f'=IF({pstat}="","",IF(OR({open_test}),"open - compare later",'
                                 f'IF({pstat}={status},"same outcome","DIFFERENT outcome")))')
        review[f"{C_H1}{r}"] = f'=IF({rank}="","",IF({rank}=1,1,0))'
        review[f"{C_H3}{r}"] = f'=IF({rank}="","",IF({rank}>=1,1,0))'
        for col in (C_RANK, C_PSTAT, C_OUT, C_H1, C_H3):
            review[f"{col}{r}"].font, review[f"{col}{r}"].fill = CALC_FONT, fill
            review[f"{col}{r}"].alignment = WRAP_TOP

        # the single input: dropdown with this row's own match IDs + None
        dv = DataValidation(type="list", formula1='"' + ",".join(ids + [NONE_CHOICE]) + '"', allow_blank=True,
                            promptTitle="Which match is the SAME issue?",
                            prompt="Pick the ID that is the same problem (same symptom, scope and cause). "
                                   "Pick None if no match is the same issue.")
        review.add_data_validation(dv)
        dv.add(review[pick])
        review[pick].fill = INPUT_FILL
        review[f"{RC['notes']}{r}"].fill = INPUT_FILL

        _link(review[f"A{r}"], browse(t["jira_id"]))
        review[f"{C_SIM}{r}"].number_format = "0.000"
        review[f"{RC['gap top1-top2']}{r}"].number_format = "0.000"
        review.row_dimensions[r].height = 96
    last = max(len(tickets) + 1, 2)
    review.auto_filter.ref = f"A1:{get_column_letter(len(REVIEW_COLUMNS))}{last}"
    review.conditional_formatting.add(f"{C_SIM}2:{C_SIM}{last}", ColorScaleRule(
        start_type="num", start_value=0.5, start_color="F8696B", mid_type="num", mid_value=0.7,
        mid_color="FFEB84", end_type="num", end_value=0.9, end_color="63BE7B"))
    review.conditional_formatting.add(f"{C_OUT}2:{C_OUT}{last}", FormulaRule(
        formula=[f'{C_OUT}2="DIFFERENT outcome"'], fill=ALERT_FILL, font=Font(bold=True, color="9C0006")))

    # ---------------- Match details (reading only) ----------------
    det_cols = [("new_jira_id", 12), ("new_status", 13), ("rank", 6), ("match_jira_id", 12), ("similarity", 10),
                ("match_status", 14), ("match_product", 16), ("same_product", 8), ("match_summary", 40),
                ("match_description", 80)]
    _header(details, det_cols, freeze="E2")
    dr = 2
    for t in tickets:
        fill = _fill_for(t["status"], nab)
        for m in t["matches"]:
            same = "Y" if (t["product"] and m["product"] and t["product"].lower() == m["product"].lower()) else "N"
            vals = [t["jira_id"], t["status"] or "", m["rank"], m["match_jira_id"], round(m["similarity"], 4),
                    m["status"] or "", m["product"] or "", same, clean_summary(m["summary"]),
                    _short(m["description"], DESC_LIMIT_DETAILS)]
            for c_idx, v in enumerate(vals, 1):
                cell = details.cell(row=dr, column=c_idx, value=v)
                cell.alignment, cell.fill = WRAP_TOP, fill
            _link(details[f"A{dr}"], browse(t["jira_id"]))
            _link(details[f"D{dr}"], browse(m["match_jira_id"]))
            details[f"E{dr}"].number_format = "0.000"
            details.row_dimensions[dr].height = 80
            dr += 1
    details.auto_filter.ref = f"A1:{get_column_letter(len(det_cols))}{max(dr - 1, 1)}"

    # ---------------- Threshold ----------------
    def rng(col: str) -> str:
        return f"Review!${col}$2:${col}${last}"

    st_r, sim_r, top1_r = rng(C_STATUS), rng(C_SIM), rng(C_TOP1)
    pick_r, rank_r, out_r, h1_r, h3_r = rng(C_PICK), rng(C_RANK), rng(C_OUT), rng(C_H1), rng(C_H3)
    thr_cols = [("threshold (max similarity >=)", 13),
                ("tickets at/above", 10), ("share of all tickets", 10), ("reviewed at/above", 10),
                ("rank-1 correct", 9), ("precision@1", 10), ("hit@3 rate", 9),
                ("correct match but below threshold (missed)", 14),
                (f'"{nab}" tickets at/above', 11), (f'"{REAL_BUG_STATUS}" tickets at/above', 12),
                (f'top-1 match is "{nab}"', 11), ("DIFFERENT outcome at/above (risky)", 12)]
    _header(thr, thr_cols, freeze="A2")
    for i, t in enumerate(THRESHOLDS, 2):
        ge = f'{sim_r},">="&$A{i}'
        thr.append([
            t,
            f"=COUNTIFS({ge})",
            f'=IFERROR(B{i}/COUNT({sim_r}),0)',
            f'=COUNTIFS({ge},{pick_r},"<>")',
            f"=COUNTIFS({ge},{h1_r},1)",
            f'=IF(D{i}=0,"",E{i}/D{i})',
            f'=IF(D{i}=0,"",COUNTIFS({ge},{h3_r},1)/D{i})',
            f'=COUNTIFS({sim_r},"<"&$A{i},{h3_r},1)',
            f"=COUNTIFS({ge},{st_r},{_xl(nab)})",
            f"=COUNTIFS({ge},{st_r},{_xl(REAL_BUG_STATUS)})",
            f"=COUNTIFS({ge},{top1_r},{_xl(nab)})",
            f'=COUNTIFS({ge},{out_r},"DIFFERENT outcome")',
        ])
        thr.cell(row=i, column=1).number_format = "0.000"
        for col in (3, 6, 7):
            thr.cell(row=i, column=col).number_format = "0%"
    last_thr = len(THRESHOLDS) + 1
    thr.conditional_formatting.add(f"F2:F{last_thr}", ColorScaleRule(
        start_type="num", start_value=0, start_color="F8696B", end_type="num", end_value=1, end_color="63BE7B"))
    note = last_thr + 2
    thr.cell(row=note, column=1, value=(
        "Read across a row: if only tickets whose max similarity is >= the threshold are treated as a match, "
        "'tickets at/above' is how many get through, 'precision@1' how often rank 1 was really the same issue "
        "(over the reviewed ones), 'hit@3' how often one of the top 3 was, 'missed' = tickets with a correct match "
        "that fall below the cut-off, and 'DIFFERENT outcome' = same issue found but the historical ticket ended "
        "with a different status than the new one (e.g. old one Not a bug, new one a real bug)."
    )).alignment = WRAP_TOP
    thr.merge_cells(start_row=note, start_column=1, end_row=note + 3, end_column=12)

    # ---------------- Summary ----------------
    present = sorted({t["status"] or "(none)" for t in tickets}, key=lambda s: -sum(
        1 for t in tickets if (t["status"] or "(none)") == s))
    rows: list[tuple[str, str, str | None]] = [("New tickets", f"=COUNTA({rng('A')})", None)]
    rows += [(f"   status now: {s}", f"=COUNTIF({st_r},{_xl(s)})", None) for s in present]
    rows += [
        ("Reviewed (a pick was made)", f'=COUNTIF({pick_r},"<>")', None),
        ("hit@1  (rank 1 is the same issue)", f'=IFERROR(AVERAGE({h1_r}),"")', "0%"),
        ("hit@3  (one of the top 3 is the same issue)", f'=IFERROR(AVERAGE({h3_r}),"")', "0%"),
        ("Same issue found at rank 2 or 3", f"=COUNTIF({rank_r},2)+COUNTIF({rank_r},3)", None),
        ("No same issue in top 3 (None)", f"=COUNTIF({rank_r},0)", None),
        ("Same issue found - same outcome", f'=COUNTIF({out_r},"same outcome")', None),
        ("Same issue found - DIFFERENT outcome (check these!)", f'=COUNTIF({out_r},"DIFFERENT outcome")', None),
        ("Same issue found - new ticket still open", f'=COUNTIF({out_r},"open - compare later")', None),
        ("Avg max similarity - same issue found", f'=IFERROR(AVERAGEIF({h3_r},1,{sim_r}),"")', "0.000"),
        ("Avg max similarity - no same issue", f'=IFERROR(AVERAGEIF({h3_r},0,{sim_r}),"")', "0.000"),
        (f'Avg max similarity - "{nab}" tickets', f'=IFERROR(AVERAGEIF({st_r},{_xl(nab)},{sim_r}),"")', "0.000"),
        (f'Avg max similarity - "{REAL_BUG_STATUS}" tickets',
         f'=IFERROR(AVERAGEIF({st_r},{_xl(REAL_BUG_STATUS)},{sim_r}),"")', "0.000"),
        (f'Highest max similarity of a "{REAL_BUG_STATUS}" ticket',
         f'=IFERROR(_xlfn.MAXIFS({sim_r},{st_r},{_xl(REAL_BUG_STATUS)}),"")', "0.000"),
    ]
    _header(summ, [("metric", 58), ("value", 14)], freeze="A2")
    for i, (name, formula, fmt) in enumerate(rows, 2):
        summ.cell(row=i, column=1, value=name)
        c = summ.cell(row=i, column=2, value=formula)
        if fmt:
            c.number_format = fmt

    wb.active = wb.sheetnames.index("Review")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)

    with out_path.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow([h for h, _ in REVIEW_COLUMNS[:STATIC_COLUMNS]] + ["match_ids"])
        w.writerows(csv_rows)
    return out_path


def _how_to(ws, meta: dict[str, Any], top_k: int, nab: str) -> None:
    ws.title = "How to use"
    ws.column_dimensions["A"].width = 120
    by_status = ", ".join(f"{k} {v}" for k, v in meta.get("by_status", {}).items())
    lines = [
        ("Review of new tickets against historical tickets", Font(bold=True, size=14)),
        (f"Generated: {meta.get('generated_at')}", None),
        (f"Historical tickets searched: {meta.get('historical_count')} (created on/before {meta.get('cutoff')}; "
         f"statuses: {', '.join(meta.get('historical_statuses', []))})", None),
        (f"New tickets: {meta.get('new_count')} created {meta.get('since')} to {meta.get('until') or 'today'}  "
         f"({by_status})", None),
        (f"Embedding model: {meta.get('model', '-')}.  Threshold: {meta.get('threshold', '-')} "
         f"(strong match: {meta.get('strong_threshold', '-')}). 'above threshold' = yes / strong / no, "
         f"based on max_similarity; {meta.get('above_threshold', '-')} ticket(s) are at or above the threshold.",
         None),
        ("", None),
        ("1. Open 'Review': ONE row per new ticket, sorted by max similarity (highest first).", None),
        (f"2. Read the new ticket and its {top_k} matches in the same row. 'top_matches' shows "
         "ID - similarity - the status the historical ticket was closed with.", None),
        ("3. In the yellow 'same_issue_match' column pick the ID that is the SAME issue (same symptom, scope and "
         "cause), or 'None'. That is the only input; everything to the right is calculated.", None),
        ("   Need more detail? 'Match details' has the full description of every match; every ID is a Jira link.", None),
        ("4. 'outcome_check' compares the picked historical ticket's status with the new ticket's status now. "
         "'DIFFERENT outcome' (red) = same symptom, different ending - e.g. an old 'invitation not received' was "
         f"'{nab}' (mailbox full), the new one is a real bug. These show where auto-marking would be risky.", None),
        ("5. 'Threshold' and 'Summary' recalculate from your picks. Use 'Threshold' to choose the similarity cut-off "
         "for treating a ticket as a known match.", None),
        ("", None),
        (f"Row colours (new ticket's status now): blue = {nab}, orange = {REAL_BUG_STATUS}, grey = still open "
         f"({', '.join(OPEN_STATUSES)}), white = other closed statuses (Done, Closed, ...).", None),
        ("max_similarity = similarity of the best match (0-1, higher = closer). gap top1-top2 = how far ahead the "
         "best match is (a big gap = one clear winner).", None),
        ("Descriptions are cleaned (emails, slugs, names removed) and shortened; open the Jira link for full text.", None),
    ]
    for i, (text, font) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if font:
            c.font = font
