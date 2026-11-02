"""
Browse & edit tab for CAGE AI.

Ports the grading workflow of the original CAGE (Java) tool:
  * Open / Next / Previous student files, auto-save on navigation
  * "Code Segmentation" mode (read-only text): double-click a line to insert an empty
    /** ASSESSMENT */ block, double-click a block to delete it
  * "Code Grading" mode (editable): feedback tree for the segment under the cursor, filled from what has
    been written for the same segment in other students' files; double-click an entry to apply its grade+feedback
  * Reused-feedback counter per grader, tooltip with the code that earned a feedback
  * Line numbers with ASSESSMENT lines in red, file-name colour status (red / blue / green), segment count
  * "Check Segments" audit, undo, font size, violation warnings
plus a grade table (max / final / ML / LLM) and "Update final scores" specific to CAGE AI.
"""
from __future__ import annotations

import bisect
import csv
import os
import platform
import re
import shutil
import subprocess
import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox, ttk

from segments import (GRADE_RE, MARKER_RE, atomic_write, get_ref_tag, in_control_body, markers_in_control_bodies,
                      parse_segments, read_text, ref_for_annotated, ref_for_text, list_ref_files, student_id_from_file,
                      set_grade, valid_grade_lines, violation_header)
from tooltip import tip

TEXT_EXT = {".txt", ".java", ".c", ".cpp", ".cc", ".h", ".hpp", ".py", ".csv", ".json", ".md", ".bak", ".log"}
CODE_EXT = {".txt", ".java", ".c", ".cpp", ".cc", ".h", ".hpp", ".py"}
MAX_BYTES = 3_000_000
ENCODINGS = ["utf-8", "cp1254", "latin-1"]
MONO = "Menlo" if sys.platform == "darwin" else ("Consolas" if sys.platform == "win32" else "DejaVu Sans Mono")
DECORATE_DELAY_MS = 150
LOW_CONFIDENCE = 0.5
STUDENT_FILE_RE = re.compile(r"^S\d+", re.I)


def natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def line_starts(content: str):
    return [0] + [m.end() for m in re.finditer("\n", content)]


def tk_index(off: int, starts) -> str:
    """Tk 'line.col' index of a character offset (cheaper than '1.0+Nc', which Tk resolves by counting from the top)."""
    ln = bisect.bisect_right(starts, off) - 1
    return f"{ln + 1}.{off - starts[ln]}"


def file_sig(path):
    try:
        st = os.stat(path)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


class FileBrowser(ttk.Frame):
    def __init__(self, master, folder_var: tk.StringVar, on_export, stats_dir: str, on_excel=None, on_mail=None, refcode_var=None):
        super().__init__(master)
        self.folder_var, self.on_export, self.stats_dir = folder_var, on_export, stats_dir
        self.on_excel, self.on_mail = on_excel, on_mail
        self.path = None
        self.enc = "utf-8"
        self.crlf = False
        self.dirty = False
        self.seg_idx = 0
        self._bad_markers = 0
        self._scores = None
        self._pool_cache = {}         # path -> (signature, (ref tag, segments))
        self._sib_cache = {}          # question dir -> (dir signatures, [files])
        self._kind_cache = None       # (path, kind)
        self._ref_cache = {}          # (path, tag) -> (ref name, segments)
        self._disk_sig = None         # file signature when the open file was loaded / saved
        self._fb_map = {}             # feedback-tree iid -> (grade, feedback)
        self._pool_cur = {}
        self._nlines = -1
        self._deco_job = None
        self._refresh_job = None
        self._tip = None
        self._tip_job = None
        self.reuse_count = 0
        self.grade_vars = []
        self.grade_entries = []
        self.total_max = 0
        self.font = tkfont.Font(family=MONO, size=12)
        self.mode = tk.StringVar(value="grade")
        self.detect = tk.BooleanVar(value=False)
        self.user = tk.StringVar(value=self._last_user() or platform.node().split('.')[0])
        self.refcode = refcode_var if refcode_var is not None else tk.StringVar(value="RefCode")
        self._build()
        self.folder_var.trace_add("write", lambda *a: self._schedule_refresh())
        self.mode.trace_add("write", lambda *a: self._apply_mode())
        self.refcode.trace_add("write", lambda *a: self._on_refcode())
        self._load_stats()

    # ================================================================= layout
    def _build(self):
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)

        # ---- left: file tree
        left = ttk.Frame(pw)
        pw.add(left, weight=1)
        bar = ttk.Frame(left)
        bar.pack(fill="x", padx=4, pady=4)
        self.search = tk.StringVar()
        e = ttk.Entry(bar, textvariable=self.search)
        e.pack(side="left", fill="x", expand=True)
        e.bind("<Return>", lambda ev: self.refresh())
        tip(e, "Type part of a file name and press Enter to filter the file tree.")
        tip(ttk.Button(bar, text="Find", width=5, command=self.refresh), "Show only files whose name contains the text.").pack(side="left", padx=2)
        tip(ttk.Button(bar, text="Refresh", width=7, command=self.refresh), "Re-read the exam folder (new or changed files).").pack(side="left")
        self.tree = ttk.Treeview(left, show="tree", selectmode="browse")
        sb = ttk.Scrollbar(left, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True, padx=(4, 0))
        self.tree.bind("<<TreeviewOpen>>", self._on_open_node)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        tip(ttk.Button(left, text="Show in file manager", command=self.reveal),
            "Open the folder of the current file in Explorer / Finder.").pack(fill="x", padx=4, pady=4)

        # ---- right
        right = ttk.Frame(pw)
        pw.add(right, weight=5)

        tb = ttk.Frame(right)
        tb.pack(fill="x", padx=4, pady=(4, 0))
        keys = ("", "") if sys.platform == "darwin" else (" (Alt+Left)", " (Alt+Right)")
        tip(ttk.Button(tb, text="<< Previous", command=lambda: self.step(-1)),
            f"Save and open the previous student file in this folder{keys[0]}.").pack(side="left")
        tip(ttk.Button(tb, text="Next >>", command=lambda: self.step(1)),
            f"Save and open the next student file in this folder{keys[1]}.").pack(side="left", padx=2)
        tip(ttk.Button(tb, text="Check Segments", command=self.audit),
            "List the annotated files with a wrong number of segments or missing / invalid grades.").pack(side="left", padx=(8, 2))
        tip(ttk.Button(tb, text="Save", command=self.save),
            "Write the file to disk (Ctrl+S / Cmd+S). A .bak copy of the original is kept in the backup/ folder the first time.").pack(side="left", padx=2)
        tip(ttk.Button(tb, text="Reload", command=lambda: self.load(self.path, force=True)),
            "Re-read the file from disk and discard unsaved changes.").pack(side="left", padx=2)
        tip(ttk.Button(tb, text="Update final scores", command=self.export),
            "Rebuild Output_Final_<date>.csv and final_scores_<date>.csv from the grades in all annotated files.").pack(side="left", padx=(8, 2))
        tip(ttk.Button(tb, text="Export Excel", command=lambda: self._call(self.on_excel)),
            "Export the grades of the exam to an Excel workbook.").pack(side="left", padx=(8, 2))
        tip(ttk.Button(tb, text="Send Mails", command=lambda: self._call(self.on_mail)),
            "E-mail every student their graded file and feedback (uses the SMTP settings in appconfig.json).").pack(side="left", padx=2)

        info = ttk.Frame(right)
        info.pack(fill="x", padx=6, pady=2)
        self.file_lbl = tk.Label(info, text="(no file)", font=("TkDefaultFont", 11, "bold"), fg="red", anchor="w")
        self.file_lbl.pack(side="left")
        self.seg_lbl = tk.Label(info, text="", font=("TkDefaultFont", 11, "bold"), anchor="w")
        self.seg_lbl.pack(side="left", padx=14)
        self.reuse_lbl = tk.Label(info, text="REUSED FEEDBACKS: 0", font=("TkDefaultFont", 10, "bold"), fg="red")
        self.reuse_lbl.pack(side="right")

        self.grades = ttk.LabelFrame(right, text="Grades")
        self.grade_inner = ttk.Frame(self.grades)
        self.grade_inner.pack(fill="x", padx=6, pady=3)

        body = ttk.PanedWindow(right, orient="horizontal")
        self.body = body
        body.pack(fill="both", expand=True, padx=4, pady=2)

        editor = ttk.Frame(body)
        body.add(editor, weight=4)
        self.lnum = tk.Text(editor, width=5, padx=4, takefocus=0, border=0, background="#eeeeee",
                            state="disabled", wrap="none", font=self.font, cursor="arrow")
        self.lnum.tag_configure("red", foreground="red")
        self.lnum.tag_configure("right", justify="right")
        self.text = tk.Text(editor, wrap="none", undo=True, font=self.font, maxundo=500)
        self.ys = ttk.Scrollbar(editor, command=self._yview)
        xs = ttk.Scrollbar(editor, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=self._yscroll, xscrollcommand=xs.set)
        self.ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.lnum.pack(side="left", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.lnum.bind(ev, self._wheel_from_lnum)
        self.bold_font = tkfont.Font(family=MONO, size=12, weight="bold")
        self.text.tag_configure("marker", background="#fff3b0")
        self.text.tag_configure("grade", background="#ffd27f", font=self.bold_font)
        self.text.tag_configure("warn", foreground="#b00020")
        self.text.bind("<<Modified>>", self._on_modified)
        self.text.bind("<Double-Button-1>", self._on_double)
        self.text.bind("<ButtonRelease-1>", self._on_click)
        self.text.bind("<KeyRelease>", self._on_key_move)
        self._bind_keys(self.text)

        fb = ttk.Frame(body)
        body.add(fb, weight=1)
        self.fb_title = ttk.Label(fb, text="FEEDBACKS", font=("TkDefaultFont", 10, "bold"))
        self.fb_title.pack(anchor="w", padx=4)
        ft = ttk.Frame(fb)
        ft.pack(fill="both", expand=True)
        self.fb_tree = ttk.Treeview(ft, show="tree", selectmode="browse")
        fsb = ttk.Scrollbar(ft, command=self.fb_tree.yview)
        self.fb_tree.configure(yscrollcommand=fsb.set)
        fsb.pack(side="right", fill="y")
        self.fb_tree.pack(fill="both", expand=True)
        self.fb_tree.bind("<Double-Button-1>", self._on_fb_double)
        self.fb_tree.bind("<Return>", self._on_fb_return)
        self.fb_tree.bind("<<TreeviewSelect>>", self._on_fb_select)
        self.fb_tree.bind("<Leave>", lambda e: self._hide_tip())
        ttk.Label(fb, text="Double-click a feedback (or select it\nand press Enter) to apply it\nto the current segment.",
                  foreground="#666").pack(anchor="w", padx=4)

        bottom = ttk.Frame(right)
        bottom.pack(fill="x", padx=6, pady=(2, 2))
        tip(ttk.Radiobutton(bottom, text="Code Segmentation", variable=self.mode, value="seg"),
            "Define the segments by hand: double-click a code line to insert an ASSESSMENT block above it, "
            "double-click a block to delete it. Works on original and annotated student files.").pack(side="left")
        tip(ttk.Radiobutton(bottom, text="Code Grading", variable=self.mode, value="grade"),
            "Edit grades and feedback by hand (type, or double-click a suggested feedback on the right). "
            "Works on original and annotated student files.").pack(side="left", padx=6)
        tip(ttk.Checkbutton(bottom, text="Detect violations", variable=self.detect),
            "When a file is opened in grading mode, add '// WARNING!' lines for suspicious code (off by default).").pack(side="left", padx=6)
        ttk.Label(bottom, text="RefCode:").pack(side="left", padx=(12, 2))
        re_ = tip(ttk.Entry(bottom, textvariable=self.refcode, width=10),
                  "Name of the default reference file (RefCode, RefCode2...) used when a student file has no /*RefCodeN*/ tag.")
        re_.pack(side="left")
        ttk.Label(bottom, text="Grader:").pack(side="left", padx=(12, 2))
        ue = tip(ttk.Entry(bottom, textvariable=self.user, width=12),
                 "Name of the grader (default: this computer's name). Reused-feedback statistics are kept per grader.")
        ue.pack(side="left")
        ue.bind("<Return>", lambda e: self._load_stats())
        ue.bind("<FocusOut>", lambda e: self._load_stats())
        self.size = tk.IntVar(value=12)
        cb = ttk.Combobox(bottom, width=4, state="readonly", values=list(range(8, 25)), textvariable=self.size)
        cb.pack(side="right")
        ttk.Label(bottom, text="Font size:").pack(side="right", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._set_font())
        self.status = ttk.Label(right, text="", anchor="w", foreground="#444")
        self.status.pack(fill="x", padx=6, pady=(0, 2))
        self._apply_mode()

    def _bind_keys(self, w):
        mod = "Command" if sys.platform == "darwin" else "Control"
        w.bind(f"<{mod}-s>", lambda e: (self.save(), "break")[1])
        if sys.platform != "darwin":         # Option+Left/Right is word movement on macOS
            w.bind("<Alt-Right>", lambda e: (self.step(1), "break")[1])
            w.bind("<Alt-Left>", lambda e: (self.step(-1), "break")[1])
        if w is self.text:
            w.bind(f"<{mod}-z>", lambda e: (self._undo(), "break")[1])

    def _on_refcode(self):
        import segments
        segments.DEFAULT_REF = self.refcode.get().strip() or "RefCode"
        self._ref_cache.clear()
        if self.path:
            self._refresh_all()

    # ================================================================= small helpers
    def _set_font(self):
        self.font.configure(size=self.size.get())
        self.bold_font.configure(size=self.size.get())
        self._nlines = -1
        self._linenumbers()

    def _yview(self, *a):
        self.text.yview(*a)
        self.lnum.yview_moveto(self.text.yview()[0])

    def _yscroll(self, first, last):
        self.ys.set(first, last)
        self.lnum.yview_moveto(first)

    def _wheel_from_lnum(self, e):
        d = -1 if (getattr(e, "delta", 0) > 0 or e.num == 4) else 1
        self.text.yview_scroll(d * (1 if sys.platform == "darwin" else 3), "units")
        return "break"

    def _edit(self, fn):
        """Run a programmatic text change even when the widget is read-only, as ONE undo step (Tk would otherwise
        record a delete+insert as two steps, and Ctrl+Z would leave a block half removed)."""
        st = str(self.text.cget("state"))
        self.text.configure(state="normal", autoseparators=False)
        self.text.edit_separator()
        try:
            return fn()
        finally:
            self.text.edit_separator()
            self.text.configure(state=st, autoseparators=True)

    def _content(self):
        return self.text.get("1.0", "end-1c")

    def _offset(self, idx):
        return len(self.text.get("1.0", idx))

    def _apply_mode(self):
        self.text.configure(state="normal" if self.mode.get() == "grade" else "disabled")
        self.status.configure(text="Segmentation mode: double-click a line to insert an ASSESSMENT block, "
                                   "double-click a block to delete it." if self.mode.get() == "seg"
                              else "Grading mode: click in a segment, double-click a feedback on the right to apply it.")

    def _kind(self):
        """'annotated' (Assessment/<ID>.txt), 'student' (an original S#####.txt next to RefCode files) or None."""
        if not self.path:
            return None
        if self._kind_cache and self._kind_cache[0] == self.path:
            return self._kind_cache[1]
        base = os.path.basename(self.path)
        d = os.path.dirname(self.path)
        k = None
        if (os.path.splitext(base)[1].lower() in CODE_EXT and STUDENT_FILE_RE.match(base)
                and os.path.basename(d).lower() == "assessment"):
            k = "annotated"
        elif (os.path.splitext(base)[1].lower() in CODE_EXT and STUDENT_FILE_RE.match(base)
              and os.path.basename(d).lower() != "assessment"):
            try:
                if list_ref_files(d):
                    k = "student"
            except OSError:
                pass
        self._kind_cache = (self.path, k)
        return k

    def _is_annotated(self):
        return self._kind() == "annotated"

    def _qdir(self):
        return os.path.dirname(os.path.dirname(self.path)) if self._is_annotated() else os.path.dirname(self.path)

    def _ctx(self):
        """(student id, question folder name) of the open student / annotated file."""
        base = os.path.basename(self.path)
        if self._kind() == "annotated":
            return os.path.splitext(base)[0], os.path.basename(os.path.dirname(os.path.dirname(self.path)))
        return student_id_from_file(base), os.path.basename(os.path.dirname(self.path))

    def _ref_segments(self, content=None):
        """(ref name, [reference Segment]) for the open file, or (None, []). Cached until the file / folder is reloaded."""
        k = self._kind()
        if not k:
            return None, []
        tag = None
        if k == "student":
            tag = get_ref_tag(self._content() if content is None else content)
        key = (self.path, tag)
        hit = self._ref_cache.get(key)
        if hit is None:
            try:
                hit = ref_for_annotated(self.path) if k == "annotated" else ref_for_text(os.path.dirname(self.path),
                                                                                         content or self._content())
            except OSError:
                hit = (None, [])
            self._ref_cache[key] = hit
        return hit

    def _last_user(self):
        try:
            with open(os.path.join(self.stats_dir, "last_user.txt"), encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError:
            return ""

    # ================================================================= stats (reused feedbacks)
    def _stats_file(self):
        u = re.sub(r"[^\w.-]", "_", (self.user.get() or "default").strip().lower())
        return os.path.join(self.stats_dir, f"{u}_stats.txt")

    def _load_stats(self):
        self.reuse_count = 0
        try:
            with open(self._stats_file(), encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("reusedFeedbacks="):
                        self.reuse_count = int(line.split("=")[1])
        except (OSError, ValueError):
            pass
        self.reuse_lbl.configure(text=f"REUSED FEEDBACKS: {self.reuse_count}")
        try:
            os.makedirs(self.stats_dir, exist_ok=True)
            atomic_write(os.path.join(self.stats_dir, "last_user.txt"), self.user.get().strip())
        except OSError:
            pass

    def _save_stats(self):
        try:
            os.makedirs(self.stats_dir, exist_ok=True)
            atomic_write(self._stats_file(), f"reusedFeedbacks={self.reuse_count}")
        except OSError:
            pass
        self.reuse_lbl.configure(text=f"REUSED FEEDBACKS: {self.reuse_count}")

    # ================================================================= file tree
    def root_dir(self):
        d = self.folder_var.get()
        return d if os.path.isdir(d) else None

    def _schedule_refresh(self):
        """Typing a folder path fires on every key; rebuild the tree once typing pauses."""
        if self._refresh_job:
            self.after_cancel(self._refresh_job)
        self._refresh_job = self.after(300, self.refresh)

    def refresh(self):
        if self._refresh_job:
            self.after_cancel(self._refresh_job)
            self._refresh_job = None
        self.tree.delete(*self.tree.get_children())
        self._scores = None
        self._pool_cache.clear()
        self._sib_cache.clear()
        self._ref_cache.clear()
        self._kind_cache = None
        root = self.root_dir()
        if not root:
            return
        q = self.search.get().strip().lower()
        if q:
            self._populate_filtered(root, q)
        else:
            self._populate("", root)
        if self.path:
            disk = file_sig(self.path)
            if not self.dirty and disk is not None and self._disk_sig is not None and disk != self._disk_sig:
                self.load(self.path)          # rewritten on disk (e.g. by an AI run) and nothing unsaved to lose
                self.status.configure(text="The open file was changed on disk and has been reloaded.")
            else:
                self._build_grades()
                self._build_feedback_tree()
            self._reveal_in_tree(self.path)

    def _entries(self, d):
        try:
            names = [n for n in os.listdir(d) if not n.startswith((".", "_", "~"))]
        except OSError:
            return []
        dirs, files = [], []
        for n in names:
            p = os.path.join(d, n)
            if os.path.isdir(p):
                dirs.append(n)
            elif os.path.splitext(n)[1].lower() in TEXT_EXT:
                files.append(n)
        return [(n, True) for n in sorted(dirs, key=natural)] + [(n, False) for n in sorted(files, key=natural)]

    def _populate(self, parent, d):
        for n, isdir in self._entries(d):
            p = os.path.join(d, n)
            if self.tree.exists(p):
                continue
            iid = self.tree.insert(parent, "end", iid=p, text=("[ ] " if isdir else "") + n)
            if isdir:
                self.tree.insert(iid, "end", iid=p + "<dummy>", text="")

    def _expand(self, iid):
        kids = self.tree.get_children(iid)
        if len(kids) == 1 and kids[0].endswith("<dummy>"):
            self.tree.delete(kids[0])
            self._populate(iid, iid)
        self.tree.item(iid, open=True)

    def _on_open_node(self, _):
        iid = self.tree.focus()
        if iid:
            self._expand(iid)

    def _populate_filtered(self, root, q):
        hits = 0
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted([d for d in dns if not d.startswith((".", "_"))], key=natural)
            for f in sorted(fns, key=natural):
                if q in f.lower() and os.path.splitext(f)[1].lower() in TEXT_EXT and not f.startswith("."):
                    p = os.path.join(dp, f)
                    self.tree.insert("", "end", iid=p, text=os.path.relpath(p, root))
                    hits += 1
                    if hits >= 2000:
                        return

    def _on_select(self, _):
        sel = self.tree.selection()
        if sel and sel[0] != self.path and os.path.isfile(sel[0]):
            if not self._confirm_leave():
                if self.path and self.tree.exists(self.path):
                    self.tree.selection_set(self.path)
                return
            self.load(sel[0])

    # ================================================================= file io
    def _confirm_leave(self) -> bool:
        if not self.dirty:
            return True
        r = messagebox.askyesnocancel("Unsaved changes", "Save changes to this file first?")
        if r is None:
            return False
        return self.save() if r else True

    def open_path(self, path):
        if self._confirm_leave():
            self.load(path)
            self._reveal_in_tree(path)

    def load(self, path, force=False):
        if not path:
            return
        if force and self.dirty and not messagebox.askyesno("Reload", "Discard unsaved changes?"):
            return
        try:
            if os.path.getsize(path) > MAX_BYTES:
                messagebox.showinfo("Too large", "File is larger than 3 MB; not opened.")
                return
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError as e:
            messagebox.showerror("Open", str(e))
            return
        if raw.startswith(b"\xef\xbb\xbf"):
            enc, content = "utf-8-sig", raw.decode("utf-8-sig", errors="replace")
        else:
            enc, content = "latin-1", raw.decode("latin-1")
            for e in ENCODINGS:
                try:
                    content, enc = raw.decode(e), e
                    break
                except UnicodeDecodeError:
                    continue
        same = path == self.path
        pos = self.text.yview()[0] if same else 0.0
        ins = self.text.index("insert") if same else "1.0"
        self.enc, self.path = enc, path
        self.crlf = b"\r\n" in raw[:4096]
        self._disk_sig = file_sig(path)
        content = content.replace("\r\n", "\n")
        self._kind_cache = None
        self._ref_cache.clear()

        def put():
            self.text.delete("1.0", "end")
            self.text.insert("1.0", content)
        self._edit(put)
        self.text.edit_reset()
        self.text.edit_modified(False)
        self.dirty = False
        self.text.mark_set("insert", ins)
        self.text.yview_moveto(pos)
        self.seg_idx = self._seg_at(self._offset("insert"), content) if same else (1 if MARKER_RE.search(content) else 0)
        self.seg_idx = max(self.seg_idx, 1 if MARKER_RE.search(content) else 0)
        self._bad_markers = markers_in_control_bodies(content)
        if self.detect.get() and self.mode.get() == "grade" and self._should_check_violations():
            h = violation_header(content)
            if h:
                self._edit(lambda: self.text.insert("1.0", h))
                self.dirty = True
                self.status.configure(text="Violation warnings were added at the top of the file (save to keep them).")
        self._refresh_all()

    def _should_check_violations(self):
        p = self.path.replace("\\", "/")
        base = os.path.basename(p)
        return (os.path.splitext(base)[1].lower() in CODE_EXT and "/Results/" not in p
                and not base.lower().startswith("refcode") and "/segment_" not in p)

    def save(self) -> bool:
        if not self.path:
            return False
        content = self._content()
        name = os.path.basename(self.path)
        disk = file_sig(self.path)
        if disk is not None and self._disk_sig is not None and disk != self._disk_sig:
            if not messagebox.askyesno(
                    "File changed on disk",
                    f"{name} was changed by another program (for example an AI Assessment run or 'Write ML scores') "
                    "after you opened it.\n\nOverwrite it with your version?\n\n"
                    "No = keep the version on disk (use Reload to see it)."):
                return False
        if self._kind() and disk is not None:
            bak_dir = os.path.join(os.path.dirname(self.path), "backup")
            bak = os.path.join(bak_dir, os.path.basename(self.path) + ".bak")
            if not os.path.exists(bak):
                try:
                    os.makedirs(bak_dir, exist_ok=True)
                    shutil.copy2(self.path, bak)
                except OSError:
                    pass
        data = content.replace("\n", "\r\n") if self.crlf else content
        note = ""
        try:
            raw = data.encode(self.enc)
        except UnicodeEncodeError:
            raw = data.encode("utf-8")
            note = f" (saved as UTF-8: the text contains characters that {self.enc} cannot store)"
            self.enc = "utf-8"
        try:
            atomic_write(self.path, raw)
        except OSError as e:
            messagebox.showerror("Save", f"Could not save {name}:\n{e}")
            return False
        self._disk_sig = file_sig(self.path)
        self.text.edit_modified(False)
        self.dirty = False
        self._pool_cache.pop(self.path, None)
        self._ref_cache.clear()
        self._refresh_all()
        self.status.configure(text=f"Saved {name}{note}")
        return True

    def _on_modified(self, _):
        if not self.text.edit_modified():
            return
        self.text.edit_modified(False)
        self.dirty = True
        if self.mode.get() == "grade":
            n = markers_in_control_bodies(self._content())
            if n > self._bad_markers:
                messagebox.showwarning("Insertion Error", "Cannot insert comments inside control statement bodies!")
                self.after_idle(self._undo)
                return
            self._bad_markers = n
        self.file_lbl.configure(text=os.path.basename(self.path or "") + "  *")
        self._schedule_decorate()

    def _undo(self):
        try:
            self.text.edit_undo()
        except tk.TclError:
            pass

    # ================================================================= decorations
    def _schedule_decorate(self):
        """Redraw highlights / line numbers / labels once typing pauses, not on every keystroke."""
        if self._deco_job:
            self.after_cancel(self._deco_job)
        self._deco_job = self.after(DECORATE_DELAY_MS, self._decorate)

    def _decorate(self):
        self._deco_job = None
        if not self.path:
            return
        content = self._content()
        self._highlight(content)
        self._linenumbers(content)
        self._update_status_labels(content)
        self._sync_grades(content)

    def _refresh_all(self):
        if self._deco_job:
            self.after_cancel(self._deco_job)
            self._deco_job = None
        content = self._content()
        self._highlight(content)
        self._linenumbers(content)
        self._update_status_labels(content)
        self._build_grades(content)
        self._build_feedback_tree()

    def _highlight(self, content=None):
        content = self._content() if content is None else content
        for t in ("marker", "grade", "warn"):
            self.text.tag_remove(t, "1.0", "end")
        st = line_starts(content)
        for m in MARKER_RE.finditer(content):
            self.text.tag_add("marker", tk_index(m.start(), st), tk_index(m.end(), st))
            g = GRADE_RE.search(m.group(0))
            if g:
                self.text.tag_add("grade", tk_index(m.start() + g.start(), st), tk_index(m.start() + g.end(1), st))
        for m in re.finditer(r"(?m)^[ \t]*//[ \t]*WARNING!.*$", content):
            self.text.tag_add("warn", tk_index(m.start(), st), tk_index(m.end(), st))

    def _linenumbers(self, content=None):
        content = self._content() if content is None else content
        n = content.count("\n") + 1
        self.lnum.configure(state="normal")
        if n != self._nlines:
            self.lnum.configure(font=self.font)
            self.lnum.delete("1.0", "end")
            self.lnum.insert("1.0", "\n".join(str(i) for i in range(1, n + 1)), "right")
            self._nlines = n
        self.lnum.tag_remove("red", "1.0", "end")
        st = line_starts(content)
        for m in MARKER_RE.finditer(content):
            ln = bisect.bisect_right(st, m.start())
            self.lnum.tag_add("red", f"{ln}.0", f"{ln}.end")
        self.lnum.configure(state="disabled")
        self.lnum.yview_moveto(self.text.yview()[0])

    def _expected_segments(self, content=None):
        if self._kind():
            name, segs = self._ref_segments(content)
            return name, len(segs)
        return None, None

    def _update_status_labels(self, content=None):
        if not self.path:
            return
        content = self._content() if content is None else content
        n = len(MARKER_RE.findall(content))
        name, exp = self._expected_segments(content)
        self.file_lbl.configure(text=os.path.basename(self.path) + ("  *" if self.dirty else ""))
        if exp is None:
            self.seg_lbl.configure(text=f"Segments in file: {n}", fg="black")
            self.file_lbl.configure(fg="black")
            return
        self.seg_lbl.configure(text=f"Ref: {name}   Number of Segments: {exp}   (in file: {n}"
                                    + (" - not segmented yet)" if n == 0 and self._kind() == "student" else ")"))
        if n == 0 and self._kind() == "student":
            self.file_lbl.configure(fg="black")
            self.seg_lbl.configure(fg="black")
            return
        if n != exp:
            col = "red"
        elif not valid_grade_lines(content):
            col = "blue"
        else:
            col = "#0a8f2a"
        self.file_lbl.configure(fg=col)
        self.seg_lbl.configure(fg=col)

    # ================================================================= grade table (ML / LLM)
    def _score_table(self):
        if self._scores is None:
            self._scores = {}
            import results as _res
            p = _res.latest(os.path.join(self.root_dir() or "", "Results"), "segment_scores")
            if p:
                try:
                    with open(p, newline="", encoding="utf-8-sig") as fh:
                        for r in csv.DictReader(fh):
                            try:
                                self._scores[(r["Student_ID"], r["Question_ID"], int(r["Segment_ID"]))] = r
                            except (KeyError, ValueError):
                                continue
                except Exception:
                    pass
        return self._scores

    def _build_grades(self, content=None):
        for w in self.grade_inner.winfo_children():
            w.destroy()
        self.grade_vars, self.grade_entries = [], []
        if not self._kind():
            self.grades.pack_forget()
            return
        content = self._content() if content is None else content
        self.grades.pack(fill="x", padx=4, before=self.body)
        sid, qn = self._ctx()
        _, segs = parse_segments(content)
        _, rsegs = self._ref_segments(content)
        sc = self._score_table()
        heads = ["Segment", "RefScore", "Final grade", "ML", "LLM"]
        for j, h in enumerate(heads):
            ttk.Label(self.grade_inner, text=h, font=("TkDefaultFont", 9, "bold")).grid(row=0, column=j, padx=8, sticky="w")
        self.total_max = 0
        for i, s in enumerate(segs, 1):
            r = sc.get((sid, qn, i), {})
            mx = r.get("Ref_Score", "") or (str(rsegs[i - 1].grade) if i <= len(rsegs) else "")
            try:
                self.total_max += float(mx)
            except ValueError:
                pass
            v = tk.StringVar(value=str(s.grade))
            v.trace_add("write", lambda *a: self._sum())
            self.grade_vars.append(v)
            ttk.Label(self.grade_inner, text=str(i)).grid(row=i, column=0, padx=8, sticky="w")
            ttk.Label(self.grade_inner, text=mx or "-").grid(row=i, column=1, padx=8, sticky="w")
            ent = ttk.Entry(self.grade_inner, textvariable=v, width=7)
            ent.grid(row=i, column=2, padx=8)
            ent.bind("<Return>", lambda e: (self.apply_grades(), "break")[1])
            ent.bind("<FocusIn>", lambda e, k=i: self._focus_segment(k))
            self._bind_keys(ent)
            self.grade_entries.append(ent)
            ml, conf, fg = r.get("ML_Score", "") or "-", r.get("ML_Confidence", ""), "black"
            try:
                if ml != "-" and conf != "":
                    ml += f"  ({float(conf):.0%})"
                    fg = "#c25e00" if float(conf) < LOW_CONFIDENCE else "black"
            except ValueError:
                pass
            mlw = tk.Label(self.grade_inner, text=ml, fg=fg)
            mlw.grid(row=i, column=3, padx=8, sticky="w")
            if fg != "black":
                tip(mlw, "The ML model is unsure about this segment (low class probability): check it by hand.")
            ttk.Label(self.grade_inner, text=r.get("LLM_Score", "") or "-").grid(row=i, column=4, padx=8, sticky="w")
        notes = []
        for i in range(1, len(segs) + 1):
            n = (sc.get((sid, qn, i), {}).get("Notes") or "").strip()
            if n and n not in notes:
                notes.append(n)
        if notes:
            tk.Label(self.grade_inner, text="Notes: " + " | ".join(notes), fg="#b00020", anchor="w", justify="left",
                     wraplength=720).grid(row=len(segs) + 2, column=0, columnspan=6, sticky="w", padx=8)
        elif not segs:
            tk.Label(self.grade_inner, text="No segments in this file yet: choose 'Code Segmentation' below and double-click "
                     "the first code line of each segment.", fg="#666", anchor="w").grid(row=len(segs) + 2, column=0, columnspan=6, sticky="w", padx=8)
        elif not sc:
            tk.Label(self.grade_inner, text="No AI results yet for this exam (run the AI Assessment tab first).",
                     fg="#666", anchor="w").grid(row=len(segs) + 2, column=0, columnspan=6, sticky="w", padx=8)
        self.total_lbl = ttk.Label(self.grade_inner, text="")
        self.total_lbl.grid(row=len(segs) + 1, column=0, columnspan=3, sticky="w", padx=8, pady=(3, 0))
        bf = ttk.Frame(self.grade_inner)
        bf.grid(row=len(segs) + 1, column=2, columnspan=4, pady=(3, 0), sticky="w")
        tip(ttk.Button(bf, text="Apply grades to text", command=self.apply_grades),
            "Write the numbers typed in the 'Final grade' boxes into the @grade lines of the text (or press Enter in a box).").pack(side="left", padx=(8, 4))
        tip(ttk.Button(bf, text="Use ML scores", command=lambda: self.use_scores("ML_Score")),
            "Copy the ML scores of this student into the grades and write them into the text.").pack(side="left", padx=4)
        tip(ttk.Button(bf, text="Use LLM scores", command=lambda: self.use_scores("LLM_Score")),
            "Copy the LLM scores of this student into the grades and write them into the text.").pack(side="left", padx=4)
        self._sum()

    def _sync_grades(self, content):
        """After typing in the text: keep the grade table in step with the @grade lines (rebuild only if the number of
        segments changed; never overwrite the box the user is typing in)."""
        if not self._kind():
            return
        segs = parse_segments(content)[1]
        if len(segs) != len(self.grade_vars):
            self._build_grades(content)
            if self.seg_idx > len(segs):
                self.seg_idx = len(segs)
            self._build_feedback_tree()
            return
        try:
            focus = self.focus_get()
        except (KeyError, tk.TclError):      # focus inside a combobox popdown
            focus = None
        for v, ent, s in zip(self.grade_vars, self.grade_entries, segs):
            if ent is not focus and v.get() != str(s.grade):
                v.set(str(s.grade))

    def _focus_segment(self, idx):
        if idx != self.seg_idx:
            self.seg_idx = idx
            self._build_feedback_tree()

    def use_scores(self, key: str):
        """Copy the ML or LLM scores into the grades of this file (segments without a score keep their grade)."""
        sid, qn = self._ctx()
        sc = self._score_table()
        n = 0
        for i, v in enumerate(self.grade_vars, 1):
            val = (sc.get((sid, qn, i), {}).get(key) or "").strip()
            if val != "":
                v.set(val)
                n += 1
        label = "ML" if key == "ML_Score" else "LLM"
        if not n:
            messagebox.showinfo("Grades", f"No {label} scores are stored for this file.")
            return
        if self.apply_grades():
            self.status.configure(text=f"{label} scores applied to {n} segment(s) - press Save to keep them.")

    def _sum(self):
        tot = 0.0
        for v in self.grade_vars:
            try:
                tot += float(v.get())
            except ValueError:
                pass
        mx = f" / {self.total_max:g}" if self.total_max else ""
        if hasattr(self, "total_lbl") and self.total_lbl.winfo_exists():
            self.total_lbl.configure(text=f"Total: {tot:g}{mx}")

    def apply_grades(self) -> bool:
        """Write the grade boxes into the @grade lines, changing only the blocks that differ (keeps undo, cursor, scroll)."""
        content = self._content()
        try:
            vals = [float(v.get().strip().replace(",", ".")) for v in self.grade_vars]
        except ValueError:
            messagebox.showwarning("Grades", "Grades must be numbers.")
            return False
        blocks = list(MARKER_RE.finditer(content))
        if len(vals) != len(blocks):
            messagebox.showwarning("Grades", f"The text has {len(blocks)} ASSESSMENT blocks but the table has {len(vals)} "
                                             "rows. The table has been refreshed; please check the grades again.")
            self._build_grades(content)
            return False
        if any(v < 0 for v in vals):
            messagebox.showwarning("Grades", "Grades cannot be negative.")
            return False
        _, rsegs = self._ref_segments(content)
        over = [f"segment {i}: {v:g} > max {r.grade}" for i, (v, r) in enumerate(zip(vals, rsegs), 1) if v > r.grade]
        if over and not messagebox.askyesno("Grades", "These grades are above the segment maximum:\n  "
                                            + "\n  ".join(over) + "\n\nApply anyway?"):
            return False
        changes = []
        for m, v in zip(blocks, vals):
            new = set_grade(m.group(0), 1, v)
            if new != m.group(0):
                changes.append((m.start(), m.end(), new))
        if not changes:
            self.status.configure(text="Grades already match the text.")
            return True
        st = line_starts(content)
        ins, pos = self.text.index("insert"), self.text.yview()[0]

        def put():
            for s, e, new in reversed(changes):
                self.text.delete(tk_index(s, st), tk_index(e, st))
                self.text.insert(tk_index(s, st), new)
        self._edit(put)
        self.text.mark_set("insert", ins)
        self.text.yview_moveto(pos)
        self.status.configure(text="Grades applied to text - press Save (Ctrl+S) to keep them.")
        return True

    # ================================================================= feedback tree
    def _siblings_annotated(self):
        """Files whose grades/feedback are offered for reuse: the annotated files of the question, plus original student
        files of the question that have no annotated copy (those without ASSESSMENT blocks contribute nothing).
        The listing is cached until a file is added / removed in the question folder."""
        if not self._kind():
            return []
        qdir = self._qdir()
        adir = os.path.join(qdir, "Assessment")
        key = (file_sig(qdir), file_sig(adir))
        hit = self._sib_cache.get(qdir)
        if hit and hit[0] == key:
            return hit[1]
        out, seen = [], set()
        try:
            if os.path.isdir(adir):
                for f in sorted(os.listdir(adir), key=natural):
                    if os.path.splitext(f)[1].lower() in CODE_EXT and STUDENT_FILE_RE.match(f):
                        out.append(os.path.join(adir, f))
                        seen.add(os.path.splitext(f)[0])
            for f in sorted(os.listdir(qdir), key=natural):
                if (STUDENT_FILE_RE.match(f) and os.path.splitext(f)[1].lower() in CODE_EXT
                        and student_id_from_file(f) not in seen and os.path.isfile(os.path.join(qdir, f))):
                    out.append(os.path.join(qdir, f))
        except OSError:
            pass
        self._sib_cache[qdir] = (key, out)
        return out

    def _parsed(self, p):
        sig = file_sig(p)
        if sig is None:
            return None
        c = self._pool_cache.get(p)
        if c and c[0] == sig:
            return c[1]
        try:
            text = read_text(p)
        except OSError:
            return None
        data = (get_ref_tag(text), parse_segments(text)[1])
        self._pool_cache[p] = (sig, data)
        return data

    def _pool(self, idx):
        """{grade: {feedback: [count, example_code]}} for segment idx: every grade/feedback used for it in the other
        annotated files with the same RefCode tag, plus the reference's own grade/feedback."""
        pool = {}
        cur_tag = get_ref_tag(self._content())
        cur_tag = cur_tag.lower() if cur_tag else None
        for p in self._siblings_annotated():
            d = self._parsed(p)
            if not d:
                continue
            tag, segs = d
            if (tag.lower() if tag else None) != cur_tag or len(segs) < idx:
                continue
            s = segs[idx - 1]
            e = pool.setdefault(s.grade, {}).setdefault(s.feedback.strip(), [0, s.code])
            e[0] += 1
        try:
            _, rsegs = self._ref_segments()
            if len(rsegs) >= idx:
                r = rsegs[idx - 1]
                pool.setdefault(r.grade, {}).setdefault(r.feedback.strip(), [0, r.code])
        except Exception:
            pass
        return pool

    def _build_feedback_tree(self):
        self._hide_tip()
        self.fb_tree.delete(*self.fb_tree.get_children())
        self._fb_map, self._pool_cur = {}, {}
        if not self._kind():
            self.fb_title.configure(text="FEEDBACKS")
            self.fb_tree.insert("", "end", iid="hint", text="Open a student file (S#####.txt)")
            self.fb_tree.insert("", "end", iid="hint2", text="or an Assessment/*.txt file")
            return
        if self.seg_idx < 1:
            self.fb_title.configure(text="FEEDBACKS")
            self.fb_tree.insert("", "end", iid="hint", text="No ASSESSMENT block in this file")
            return
        self.fb_title.configure(text=f"FEEDBACKS - Segment {self.seg_idx}")
        pool = self._pool_cur = self._pool(self.seg_idx)
        if not pool:
            self.fb_tree.insert("", "end", iid="hint", text="No grades/feedback yet for this segment")
            return
        n = 0
        for g in sorted(pool, key=lambda x: float(x)):
            gid = self.fb_tree.insert("", "end", text=f"{g} pts", open=True)
            for fb, (cnt, _code) in sorted(pool[g].items(), key=lambda kv: (-kv[1][0], kv[0])):
                label = fb if fb else "(no feedback text)"
                n += 1
                iid = f"f{n}"            # synthetic ids: feedback text may contain characters Tk cannot use in an id
                self._fb_map[iid] = (g, fb)
                self.fb_tree.insert(gid, "end", iid=iid, text=label + (f"  (x{cnt})" if cnt > 1 else ""))

    def _seg_at(self, offset, content=None):
        content = self._content() if content is None else content
        return sum(1 for m in MARKER_RE.finditer(content) if m.start() <= offset)

    def _track_cursor(self, index):
        n = self._seg_at(self._offset(index))
        if n != self.seg_idx and n >= 1:
            self.seg_idx = n
            self._build_feedback_tree()

    def _on_click(self, e):
        self._hide_tip()
        self._track_cursor(f"@{e.x},{e.y}")

    def _on_key_move(self, e):
        if e.keysym in ("Up", "Down", "Prior", "Next", "Home", "End") and self.path:
            self._track_cursor("insert")

    def _on_fb_select(self, _):
        self._hide_tip()
        if self._tip_job:
            self.after_cancel(self._tip_job)
            self._tip_job = None
        sel = self.fb_tree.selection()
        if sel and sel[0] in self._fb_map:
            x, y = self.winfo_pointerx(), self.winfo_pointery()
            self._tip_job = self.after(300, lambda: self._show_tip(sel[0], x, y))

    def _show_tip(self, iid, x, y):
        self._tip_job = None
        item = self._fb_map.get(iid)
        if not item:
            return
        g, fb = item
        code = self._pool_cur.get(g, {}).get(fb)
        if not code:
            return
        snippet = "\n".join(code[1].splitlines()[:18])
        self._hide_tip()
        t = tk.Toplevel(self)
        t.wm_overrideredirect(True)
        t.wm_geometry(f"+{x + 14}+{y + 10}")
        tk.Label(t, text=snippet, justify="left", background="#ffffe0", relief="solid", borderwidth=1,
                 font=(MONO, 10)).pack()
        self._tip = t
        self.after(8000, self._hide_tip)

    def _hide_tip(self):
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None

    def _apply_fb_item(self, iid):
        self._hide_tip()
        if self._tip_job:
            self.after_cancel(self._tip_job)
            self._tip_job = None
        item = self._fb_map.get(iid)
        if item:
            self.use_feedback(self.seg_idx, *item)

    def _on_fb_double(self, e):
        self._apply_fb_item(self.fb_tree.identify_row(e.y))

    def _on_fb_return(self, _):
        sel = self.fb_tree.selection()
        if sel:
            self._apply_fb_item(sel[0])

    def use_feedback(self, idx, grade, feedback):
        content = self._content()
        ms = list(MARKER_RE.finditer(content))
        if not (1 <= idx <= len(ms)):
            return
        m = ms[idx - 1]
        new = f"/** ASSESSMENT\n * @grade {grade} pts\n * @feedback {feedback}\n */"
        if m.group(0).split() == new.split():
            return                      # same grade+feedback already there: not counted as reuse
        st = line_starts(content)
        self._edit(lambda: (self.text.delete(tk_index(m.start(), st), tk_index(m.end(), st)),
                            self.text.insert(tk_index(m.start(), st), new)))
        if self.save():
            self.reuse_count += 1
            self._save_stats()

    # ================================================================= segmentation-mode / grading-mode double click
    def _on_double(self, e):
        idx = self.text.index(f"@{e.x},{e.y}")
        off = self._offset(idx)
        if self.mode.get() == "grade":
            n = self._seg_at(off)
            if n >= 1 and n != self.seg_idx:
                self.seg_idx = n
                self._build_feedback_tree()
            return                                  # normal word-selection behaviour
        self._segmentation_click(idx, off)
        return "break"

    def _segmentation_click(self, idx, off):
        if not self.path:
            return
        content = self._content()
        st = line_starts(content)
        line_no = int(idx.split(".")[0])
        line = self.text.get(f"{line_no}.0", f"{line_no}.end")
        blocks = list(MARKER_RE.finditer(content))
        hit = next((m for m in blocks if m.start() <= off <= m.end()), None)
        if in_control_body(content, off) and hit is None:
            messagebox.showwarning("Insertion Error", "Cannot insert comments inside control statement bodies!")
            return
        if hit is not None:
            if "ASSESSMENT" in line:
                graded = re.search(r"@grade\s+\S", hit.group(0)) is not None
                if graded and not messagebox.askyesno("Confirmation", "Grading has been done, delete anyway?"):
                    return
                s = content.rfind("\n", 0, hit.start()) + 1
                e = content.find("\n", hit.end())
                e = len(content) if e < 0 else e + 1
                self._edit(lambda: self.text.delete(tk_index(s, st), tk_index(e, st)))
            elif "@grade" in line and not re.search(r"@grade\s+0\b", line):
                new = set_grade(hit.group(0), 1, 0)
                self._edit(lambda: (self.text.delete(tk_index(hit.start(), st), tk_index(hit.end(), st)),
                                    self.text.insert(tk_index(hit.start(), st), new)))
            else:
                return
        else:
            block = "/** ASSESSMENT\n * @grade \n * @feedback \n */\n"
            self._edit(lambda: self.text.insert(f"{line_no}.0", block))
        self.dirty = True
        self.save()

    # ================================================================= navigation & audit
    def _nav_files(self):
        folder = os.path.dirname(self.path)
        try:
            names = sorted(os.listdir(folder), key=natural)
        except OSError:
            return []
        if self._is_annotated():
            return [os.path.join(folder, f) for f in names
                    if os.path.splitext(f)[1].lower() in CODE_EXT and STUDENT_FILE_RE.match(f)
                    and os.path.isfile(os.path.join(folder, f))]
        student = self._kind() == "student"
        return [os.path.join(folder, f) for f in names
                if os.path.splitext(f)[1].lower() in CODE_EXT and not f.startswith(".")
                and (not student or STUDENT_FILE_RE.match(f)) and os.path.isfile(os.path.join(folder, f))]

    def step(self, d):
        if not self.path:
            return
        if self.dirty and not self.save():
            return
        files = self._nav_files()
        norm = os.path.normcase(os.path.abspath(self.path))
        pos = next((i for i, f in enumerate(files) if os.path.normcase(os.path.abspath(f)) == norm), None)
        if pos is None:
            return
        i = pos + d
        if 0 <= i < len(files):
            self.load(files[i])
            self._reveal_in_tree(files[i])
            self.status.configure(text=f"File {i + 1} of {len(files)} in this folder.")
        else:
            self.status.configure(text=f"This is the {'last' if d > 0 else 'first'} file in this folder ({len(files)} files).")

    def _reveal_in_tree(self, p):
        """Select p in the file tree, expanding the (lazily loaded) folders above it."""
        root = self.root_dir()
        if not self.tree.exists(p) and root and not self.search.get().strip():
            try:
                rel = os.path.relpath(os.path.dirname(p), root)
            except ValueError:
                return
            if rel.startswith(".."):
                return
            cur = root
            for part in ([] if rel == "." else rel.split(os.sep)):
                cur = os.path.join(cur, part)
                if not self.tree.exists(cur):
                    return
                self._expand(cur)
        if self.tree.exists(p):
            self.tree.selection_set(p)
            self.tree.focus(p)
            self.tree.see(p)

    def audit(self):
        """List annotated files with a wrong segment count or malformed grades (original CAGE 'Check Segments')."""
        if self.dirty and not self.save():
            return
        root = self.root_dir()
        if self._kind() == "annotated":
            qdirs = [os.path.dirname(os.path.dirname(self.path))]
        elif self._kind() == "student":
            qdirs = [os.path.dirname(self.path)]
        elif root:
            qdirs = [os.path.join(root, d) for d in sorted(os.listdir(root), key=natural)
                     if os.path.isdir(os.path.join(root, d, "Assessment"))]
        else:
            return
        bad, total = [], 0
        for q in qdirs:
            ad = os.path.join(q, "Assessment")
            if not os.path.isdir(ad):
                continue
            for f in sorted(os.listdir(ad), key=natural):
                if not (os.path.splitext(f)[1].lower() in CODE_EXT and STUDENT_FILE_RE.match(f)):
                    continue
                total += 1
                p = os.path.join(ad, f)
                try:
                    text = read_text(p)
                    _, exp = ref_for_annotated(p)
                    n = len(MARKER_RE.findall(text))
                    why = []
                    if exp and n != len(exp):
                        why.append(f"{n} segments, expected {len(exp)}")
                    if not valid_grade_lines(text):
                        why.append("empty/invalid @grade")
                    if exp and len(exp) == n:
                        for s, r in zip(parse_segments(text)[1], exp):
                            if s.grade > r.grade:
                                why.append(f"segment {s.index}: grade {s.grade} > max {r.grade}")
                    if why:
                        bad.append((p, f"{os.path.basename(q)}/{f} - " + "; ".join(why)))
                except Exception as e:
                    bad.append((p, f"{os.path.basename(q)}/{f} (unreadable: {e})"))
        if not bad:
            messagebox.showinfo("Check Segments", f"All {total} annotated files are fully graded.")
            return
        win = tk.Toplevel(self)
        win.title(f"Incomplete / Invalid Grading ({len(bad)} of {total})")
        win.geometry("640x420")
        lb = tk.Listbox(win, font=(MONO, 10))
        sb = ttk.Scrollbar(win, command=lb.yview)
        lb.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        lb.pack(fill="both", expand=True)
        for _, label in bad:
            lb.insert("end", label)
        ttk.Label(win, text="Double-click an entry (or press Enter) to open the file.").pack(side="bottom", anchor="w", padx=6)

        def open_sel(_=None):
            if lb.curselection():
                self.open_path(bad[lb.curselection()[0]][0])
        lb.bind("<Double-Button-1>", open_sel)
        lb.bind("<Return>", open_sel)

    # ================================================================= misc actions
    def _call(self, fn):
        if fn is None:
            return
        if self.dirty and not self.save():
            return
        fn(self.root_dir())

    def export(self):
        if self.dirty and not self.save():
            return
        root = self.root_dir()
        if not root:
            messagebox.showwarning("Exam folder", "Select the exam folder first.")
            return
        try:
            self.configure(cursor="watch")
            self.update_idletasks()
            out = self.on_export(root)
            self._scores = None
            self.status.configure(text=f"Final scores updated: {out}")
            messagebox.showinfo("Final scores", f"Wrote new Output_Final_<date>.csv and final_scores_<date>.csv in:\n{out}")
        except Exception as e:
            messagebox.showerror("Final scores", f"{type(e).__name__}: {e}")
        finally:
            self.configure(cursor="")

    def reveal(self):
        p = self.path or self.root_dir()
        if not p:
            return
        folder = p if os.path.isdir(p) else os.path.dirname(p)
        try:
            if sys.platform == "win32":
                os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            messagebox.showerror("Open folder", str(e))
