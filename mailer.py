"""E-mail each student his/her assessment (port of CAGE's EmailSender, using smtplib)."""
from __future__ import annotations

import os
import re
import smtplib
import ssl
import time
from email.message import EmailMessage
from typing import Callable, List, Optional, Tuple

from segments import parse_segments, ref_for_annotated, ref_for_text, list_ref_files

PLACEHOLDERS = {"", "email@gmail.com", "app-password", "PUT-YOUR-PASSWORD-HERE"}


def read_roster(exam_dir: str, base_dir: Optional[str] = None) -> List[Tuple[str, str]]:
    """student_mails.txt: lines 'StudentID,email' (',' or ';').  Looked up in the exam folder, then the app folder."""
    for d in (exam_dir, base_dir):
        if not d:
            continue
        p = os.path.join(d, "student_mails.txt")
        if os.path.exists(p):
            out = []
            for line in open(p, encoding="utf-8-sig", errors="replace"):
                if not line.strip():
                    continue
                parts = [x.strip() for x in re.split(r"\s*[;,]\s*", line.strip())]
                if len(parts) >= 2 and "@" in parts[1]:
                    out.append((parts[0], parts[1]))
            return out
    return []


def _read(p):
    return open(p, encoding="utf-8-sig", errors="replace").read()


def student_files(exam_dir: str, sid: str, variant: str = "annotated"):
    """[(question, path, ref_path)] for one student. variant "annotated": Assessment/<ID>.txt (original file if
    there is none); "student": the original student file (annotated file if the original is missing)."""
    out = []
    for q in sorted(os.listdir(exam_dir)):
        qd = os.path.join(exam_dir, q)
        if not os.path.isdir(qd) or q.lower() in ("results", "mlmodels") or q.startswith("."):
            continue
        ann = os.path.join(qd, "Assessment", f"{sid}.txt")
        orig = next((os.path.join(qd, f) for f in sorted(os.listdir(qd))
                     if os.path.isfile(os.path.join(qd, f)) and re.match(rf"^{re.escape(sid)}(\b|_|\.)", f, re.I)), None)
        if variant == "student":
            path = orig if orig else (ann if os.path.exists(ann) else None)
        else:
            path = ann if os.path.exists(ann) else orig
        if not path:
            continue
        ref = None
        try:
            if os.path.basename(os.path.dirname(path)).lower() == "assessment":
                name, _ = ref_for_annotated(path)
            else:
                name, _ = ref_for_text(qd, _read(path))
            if name:
                ref = next((p for k, p in list_ref_files(qd).items() if k == name.lower()), None)
        except Exception:
            ref = None
        out.append((q, path, ref))
    return out


def build_body(exam_dir: str, sid: str, mode: str, ai_rows: list, variant: str = "annotated") -> Optional[str]:
    files = student_files(exam_dir, sid, variant)
    if not files:
        return None
    lines = [f"{sid}:", ""]
    if mode == "ai":
        lines.append("AI assessment (estimated scores per segment)")
        for q, _, _ in files:
            rs = sorted([r for r in ai_rows if r["Student_ID"].upper() == sid.upper() and r["Question_ID"] == q],
                        key=lambda r: int(r["Segment_ID"]))
            if rs:
                mx = sum(float(r["Ref_Score"]) for r in rs)
                for lab, k in (("ML", "ML_Score"), ("LLM", "LLM_Score")):
                    vals = [r.get(k, "") for r in rs]
                    if any(v != "" for v in vals):
                        t = sum(float(v) for v in vals if v != "")
                        lines.append(f"  {q} {lab}: {t:g} / {mx:g}   [{' '.join(str(v) for v in vals)}]")
    else:
        lines.append("Final grades per segment")
        for q, p, _ in files:
            if True:
                txt = _read(p)
                segs = parse_segments(txt)[1]
                _, rsegs = ref_for_annotated(p) if os.path.basename(os.path.dirname(p)).lower() == "assessment" else ref_for_text(os.path.dirname(p), txt)
                if segs:
                    t = sum(float(s.grade) for s in segs)
                    mx = sum(float(s.grade) for s in rsegs) if len(rsegs) == len(segs) else None
                    lines.append(f"  {q}: {t:g}" + (f" / {mx:g}" if mx is not None else "") +
                                 f"   [{' '.join(str(s.grade) for s in segs)}]")
    lines += ["", "***STUDENT CODES (annotated with assessment)***" if variant != "student" else "***STUDENT CODES (original student files)***", ""]
    for q, p, _ in files:
        lines += [f"{q}/{os.path.basename(p)}", _read(p), "", ""]
    refs = [(q, r) for q, _, r in files if r]
    if refs:
        lines += ["***REFERENCE CODES***", ""]
        for q, r in refs:
            lines += [f"{q}/{os.path.basename(r)}", _read(r), "", ""]
    return "\n".join(lines)


def with_exam_smtp(cfg: dict, exam_dir: str) -> dict:
    """If appconfig.json still has the placeholder SMTP login, use the CAGE-style <exam>/app_config.txt
    (first usable line: host,user,password)."""
    if cfg.get("smtp_user", "") not in PLACEHOLDERS and cfg.get("smtp_password", "") not in PLACEHOLDERS:
        return cfg
    p = os.path.join(exam_dir, "app_config.txt")
    if not os.path.exists(p):
        return cfg
    for line in _read(p).splitlines():
        parts = [x.strip() for x in line.strip().split(",", 2)]
        if len(parts) == 3 and parts[1] not in PLACEHOLDERS and parts[2] not in PLACEHOLDERS and "@" in parts[1]:
            return dict(cfg, smtp_host=parts[0], smtp_user=parts[1], smtp_password=parts[2])
    return cfg


def _connect(cfg: dict):
    host, port = cfg.get("smtp_host", ""), int(cfg.get("smtp_port", 587))
    user, pwd = cfg.get("smtp_user", ""), cfg.get("smtp_password", "")
    if host == "" or user in PLACEHOLDERS or pwd in PLACEHOLDERS:
        raise RuntimeError("Set smtp_host, smtp_user and smtp_password in appconfig.json first "
                           "(for Gmail use an app password).")
    sec = cfg.get("smtp_security", "starttls").lower()
    ctx = ssl.create_default_context()
    if sec == "ssl":
        s = smtplib.SMTP_SSL(host, port, context=ctx, timeout=60)
    else:
        s = smtplib.SMTP(host, port, timeout=60)
        s.ehlo()
        if sec == "starttls":
            s.starttls(context=ctx)
            s.ehlo()
    s.login(user, pwd)
    return s


def send_all(cfg: dict, exam_dir: str, base_dir: str, subject: str, mode: str, dry_run: bool = False,
             variant: str = "annotated", log: Callable[[str], None] = print, progress: Callable[[int, int], None] = lambda a, b: None,
             stop=None):
    """Returns (sent[(id,email)], skipped[(id, reason)], failed[(id, error)])."""
    cfg = with_exam_smtp(cfg, exam_dir)
    roster = read_roster(exam_dir, base_dir)
    if not roster:
        raise RuntimeError("student_mails.txt not found or empty (lines: StudentID,email) in the exam folder.")
    from exporter import collect_ai_rows
    ai_rows = collect_ai_rows(exam_dir) if mode == "ai" else []
    sent, skipped, failed = [], [], []
    srv = None if dry_run else _connect(cfg)
    delay = float(cfg.get("mail_delay_seconds", 1.5))
    try:
        for i, (sid, email) in enumerate(roster, 1):
            if stop is not None and stop.is_set():
                break
            body = build_body(exam_dir, sid, mode, ai_rows, variant)
            if body is None:
                skipped.append((sid, "no files found"))
                log(f"skip {sid}: no files found")
                progress(i, len(roster))
                continue
            try:
                if not dry_run:
                    msg = EmailMessage()
                    msg["From"], msg["To"], msg["Subject"] = cfg["smtp_user"], email, subject
                    msg.set_content(body, charset="utf-8")
                    try:
                        srv.send_message(msg)
                    except smtplib.SMTPServerDisconnected:
                        srv = _connect(cfg)
                        srv.send_message(msg)
                    time.sleep(delay)
                sent.append((sid, email))
                log(f"{'would send' if dry_run else 'sent'} {sid} -> {email}")
            except Exception as e:
                failed.append((sid, f"{type(e).__name__}: {e}"))
                log(f"FAILED {sid} -> {email}: {e}")
            progress(i, len(roster))
    finally:
        if srv is not None:
            try:
                srv.quit()
            except Exception:
                pass
    return sent, skipped, failed
