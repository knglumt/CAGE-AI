"""Excel export in the layout of the original CAGE CSV (Student ID | Q1 | Q1 Scores | ... | Total Grade)."""
from __future__ import annotations

import csv
import os
import re
import time
from typing import Dict, List, Optional

from segments import parse_segments, ref_for_annotated

from mailer import read_roster


def natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def qkey(q):
    return (not re.fullmatch(r"q\d+", q, re.I), natural(q))


def fmt(v):
    if v is None or v == "":
        return ""
    v = float(v)
    return str(int(v)) if v.is_integer() else str(v)


def collect_final_rows(exam_dir: str) -> List[dict]:
    """Segment rows from the (hand-corrected) *_annotated.txt files."""
    rows = []
    for q in sorted(os.listdir(exam_dir), key=qkey):
        ad = os.path.join(exam_dir, q, "Assessment")
        if not os.path.isdir(ad):
            continue
        for f in sorted(os.listdir(ad), key=natural):
            if not f.endswith("_annotated.txt"):
                continue
            p = os.path.join(ad, f)
            sid = f[: -len("_annotated.txt")]
            name, rsegs = ref_for_annotated(p)
            segs = parse_segments(open(p, encoding="utf-8", errors="replace").read())[1]
            if not rsegs or len(segs) != len(rsegs):
                continue
            for rs, ss in zip(rsegs, segs):
                rows.append({"Student_ID": sid, "Question_ID": q, "Segment_ID": rs.index, "Ref_File": name,
                             "Ref_Score": rs.grade, "Final_Grade": ss.grade})
    return rows


def collect_ai_rows(exam_dir: str) -> List[dict]:
    import results as _res
    p = _res.latest(os.path.join(exam_dir, "Results"), "segment_scores")
    if not p:
        return []
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["Segment_ID"] = int(r["Segment_ID"])
        r["Ref_Score"] = float(r["Ref_Score"])
    return rows


def build_wide(rows: List[dict], key: str, roster_ids: Optional[List[str]] = None):
    """Return (header, lines) in the CAGE layout.  Students of the roster without any grade get empty cells."""
    qs = sorted({r["Question_ID"] for r in rows}, key=qkey)
    header = ["Student ID"]
    for q in qs:
        header += [q, f"{q} Scores"]
    header.append("Total Grade")
    # RefCode row: the default RefCode of each question (else the first reference seen)
    ref_line, tot = ["RefCode"], 0
    for q in qs:
        qr = [r for r in rows if r["Question_ID"] == q]
        refname = next((r["Ref_File"] for r in qr if r["Ref_File"].lower() == "refcode"), qr[0]["Ref_File"])
        segs = {}
        for r in qr:
            if r["Ref_File"] == refname:
                segs[int(r["Segment_ID"])] = r["Ref_Score"]
        vals = [segs[k] for k in sorted(segs)]
        tot += sum(vals)
        ref_line += [fmt(sum(vals)), "".join(fmt(v) + " " for v in vals)]
    lines = [ref_line + [fmt(tot)]]
    by: Dict[str, Dict[str, list]] = {}
    for r in rows:
        by.setdefault(r["Student_ID"], {}).setdefault(r["Question_ID"], []).append(r)
    ids = set(by)
    for sid in (roster_ids or []):
        if sid.upper() not in {i.upper() for i in ids}:
            ids.add(sid)
    for sid in sorted(ids, key=natural):
        line, total, graded = [sid], 0, False
        for q in qs:
            rs = sorted(by.get(sid, {}).get(q, []), key=lambda r: int(r["Segment_ID"]))
            vals = [r.get(key, "") for r in rs]
            if not rs or all(v == "" for v in vals):
                line += ["", ""]
                continue
            t = sum(float(v) for v in vals if v != "")
            total += t
            graded = True
            line += [fmt(t), "".join(fmt(v) + " " for v in vals)]
        lines.append(line + [fmt(total) if graded else ""])
    return header, lines


def _write_sheet(ws, header, lines, ref_row=True):
    from openpyxl.styles import Alignment, Font, PatternFill
    ws.append(header)
    for l in lines:
        row = []
        for i, v in enumerate(l):
            # numeric cells as numbers (not the "Scores" text columns)
            if i > 0 and v != "" and re.fullmatch(r"-?\d+(\.\d+)?", str(v)):
                v = float(v) if "." in str(v) else int(v)
            row.append(v)
        ws.append(row)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(horizontal="center")
    if ref_row and ws.max_row >= 2:
        for c in ws[2]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDEBF7")
    ws.freeze_panes = "B3" if ref_row else "B2"
    for col in ws.columns:
        w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 40)


def export_excel(exam_dir: str, mode: str, out_dir: Optional[str] = None) -> str:
    """mode 'ai' -> sheets ML, LLM, Segments, Summary ; mode 'manual' -> Final, Segments, Summary."""
    from openpyxl import Workbook
    roster = [sid for sid, _ in read_roster(exam_dir)]
    final = collect_final_rows(exam_dir)
    ai = collect_ai_rows(exam_dir)
    wb = Workbook()
    wb.remove(wb.active)
    summary: Dict[str, dict] = {}

    def add_totals(rows, key, label):
        header, lines = build_wide(rows, key, roster)
        for l in lines[1:]:
            summary.setdefault(l[0], {})[label] = l[-1]
        return header, lines

    if mode == "ai":
        if not ai:
            raise RuntimeError("No AI results found. Run the AI assessment first (no Results/segment_scores_<date>.csv).")
        for key, label in (("ML_Score", "ML"), ("LLM_Score", "LLM")):
            h, l = add_totals(ai, key, label)
            _write_sheet(wb.create_sheet(label), h, l)
        seg_rows, cols = ai, ["Exam_Name", "Student_ID", "Question_ID", "Segment_ID", "Ref_File", "Ref_Score",
                              "ML_Score", "LLM_Score", "Annotated_Grade", "Notes"]
        if final:
            add_totals(final, "Final_Grade", "Final")
    else:
        if not final:
            raise RuntimeError("No annotated files found (Q*/Assessment/*_annotated.txt).")
        h, l = add_totals(final, "Final_Grade", "Final")
        _write_sheet(wb.create_sheet("Final"), h, l)
        aimap = {(r["Student_ID"], r["Question_ID"], int(r["Segment_ID"])): r for r in ai}
        seg_rows = []
        for r in final:
            a = aimap.get((r["Student_ID"], r["Question_ID"], int(r["Segment_ID"])), {})
            seg_rows.append({**r, "ML_Score": a.get("ML_Score", ""), "LLM_Score": a.get("LLM_Score", "")})
        cols = ["Student_ID", "Question_ID", "Segment_ID", "Ref_File", "Ref_Score", "Final_Grade", "ML_Score", "LLM_Score"]
        if ai:
            add_totals(ai, "ML_Score", "ML")
            add_totals(ai, "LLM_Score", "LLM")

    ws = wb.create_sheet("Segments")
    ws.append(cols)
    for r in sorted(seg_rows, key=lambda r: (qkey(r["Question_ID"]), natural(r["Student_ID"]), int(r["Segment_ID"]))):
        ws.append([r.get(c, "") for c in cols])
    from openpyxl.styles import Font, PatternFill
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="305496")
    ws.freeze_panes = "A2"

    ss = wb.create_sheet("Summary")
    labels = [x for x in ("ML", "LLM", "Final") if any(x in v for v in summary.values())]
    ss.append(["Student ID"] + [f"{x} total" for x in labels])
    for sid in sorted(summary, key=natural):
        ss.append([sid] + [(float(v) if (v := summary[sid].get(x, "")) not in ("", None) else "") for x in labels])
    for c in ss[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="305496")
    ss.freeze_panes = "A2"

    out_dir = out_dir or os.path.join(exam_dir, "Results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"Grades_{'AI' if mode == 'ai' else 'Manual'}_{time.strftime('%Y%m%d_%H%M%S')}.xlsx")
    wb.save(path)
    return path
