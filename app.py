"""CAGE AI - programming-exam assessment app (Tkinter).  Run:  python app.py   (or: python app.py --cli <exam_folder>)"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from pipeline import Pipeline  # noqa: E402
from tooltip import tip  # noqa: E402


def load_config(path=None) -> dict:
    path = path or os.path.join(BASE_DIR, "appconfig.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def run_cli(folder: str):
    Pipeline(load_config(), BASE_DIR).run(folder)


SEG_MODES = {"Code splitting": "rules",
             "LLM Splitting": "llm",
             "Code splitting (LLM Supported)": "rules_llm",          # code splitting, LLM when it fails
             "LLM Splitting (Code splitting Supported)": "llm_rules"}  # LLM splitting, code splitting when it fails
GRADE_SRC = {"ML scores": "ml", "LLM scores": "llm"}


def run_gui():
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        sys.exit("Tkinter is missing. On macOS install Python from python.org, or with Homebrew: "
                 "brew install python-tk   (then re-run).  Or use the CLI: python3 app.py --cli <exam_folder>")

    root = tk.Tk()
    root.title("CAGE AI")
    root.geometry("1000x680")
    q: "queue.Queue" = queue.Queue()
    stop = threading.Event()

    folder = tk.StringVar()
    refcode = tk.StringVar(value="RefCode")
    use_existing = tk.BooleanVar(value=False)
    _cfg0 = load_config()
    _d = _cfg0.get("ml_models_dir", "MLModels")
    ml_dir = tk.StringVar(value=_d if os.path.isabs(_d) else os.path.join(BASE_DIR, _d))
    do_ml, do_llm, force = tk.BooleanVar(value=True), tk.BooleanVar(value=False), tk.BooleanVar(value=False)

    import actions as actions_mod

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    tab1 = ttk.Frame(nb)
    nb.add(tab1, text="AI Assessment")

    top = ttk.Frame(tab1, padding=10)
    top.pack(fill="x")
    ttk.Label(top, text="Exam folder:").grid(row=0, column=0, sticky="w")
    ttk.Entry(top, textvariable=folder, width=70).grid(row=0, column=1, padx=6, sticky="we")
    tip(ttk.Button(top, text="Browse...", command=lambda: folder.set(filedialog.askdirectory(title="Select exam folder") or folder.get())),
        "Choose the exam folder (it contains Q1, Q2 ... with RefCode and S##### files).").grid(row=0, column=2)
    top.columnconfigure(1, weight=1)

    opts = ttk.Frame(tab1, padding=(10, 0))
    opts.pack(fill="x")
    tip(ttk.Checkbutton(opts, text="ML estimation", variable=do_ml),
        "Score every segment with the trained ML models (fast, no internet needed).").pack(side="left")
    tip(ttk.Checkbutton(opts, text="LLM estimation", variable=do_llm),
        "Also score every segment with the LLM configured in the LLM Settings tab (slower, uses API calls). Off by default.").pack(side="left", padx=12)
    tip(ttk.Checkbutton(opts, text="Redo everything", variable=force),
        "Ignore results of earlier runs: re-segment every student file and re-score everything. Overwrites annotated files, "
        "including grades edited by hand.").pack(side="left")
    opts2 = ttk.Frame(tab1, padding=(10, 2))
    opts2.pack(fill="x")
    tip(ttk.Checkbutton(opts2, text="Use existing segment annotations in the student files", variable=use_existing),
        "Keep the ASSESSMENT blocks already placed in the original student files (for example by hand in the Manual Assessment "
        "tab) as the segment definitions; their grades are reset. Off: blocks and scores in the originals are discarded and the "
        "files are segmented again.").pack(side="left")
    ttk.Label(opts2, text="Default RefCode:").pack(side="left", padx=(16, 2))
    tip(ttk.Entry(opts2, textvariable=refcode, width=10),
        "Reference used when a student file has no /*RefCodeN*/ tag on its first line (RefCode, RefCode2 ...).").pack(side="left")

    segrow = ttk.Frame(tab1, padding=(10, 2))
    segrow.pack(fill="x")
    ttk.Label(segrow, text="Segmentation:").pack(side="left")
    seg_cb = ttk.Combobox(segrow, state="readonly", width=40, values=list(SEG_MODES))
    tip(seg_cb, "How student files are cut into segments:\n"
                "- Code splitting: rule-based, no LLM.\n- LLM splitting: the LLM places the blocks.\n"
                "- Code splitting (LLM Supported): code splitting; the LLM is used for files where it fails.\n"
                "- LLM Splitting (Code splitting Supported): LLM splitting; code splitting is used where the LLM fails.")
    seg_cb.set(next(iter(SEG_MODES)))
    seg_cb.pack(side="left", padx=6)
    segbtn = ttk.Button(segrow, text="Student Code Segmentation")
    tip(segbtn, "Applies the selected segmentation to the ORIGINAL student files and updates them: the /** ASSESSMENT */ blocks "
                "are inserted at the segment boundaries (existing blocks, grades and feedback in those files are replaced). "
                "A copy of each original is kept as backup/<file>.bak. Nothing is scored.")
    segbtn.pack(side="left", padx=6)

    mlrow = ttk.Frame(tab1, padding=(10, 2))
    mlrow.pack(fill="x")
    ttk.Label(mlrow, text="ML models folder:").pack(side="left")
    ttk.Entry(mlrow, textvariable=ml_dir, width=50).pack(side="left", padx=6)
    ml_status = ttk.Label(mlrow, text="")

    def pick_ml():
        d = filedialog.askdirectory(title="Folder with the *_best_<score>.joblib models", initialdir=ml_dir.get())
        if d:
            ml_dir.set(d)

    def upd_ml(*_):
        from ml_scorer import scan_models
        found = scan_models(ml_dir.get())
        if found:
            ml_status.configure(text=f"{len(found)} models found (RefScores {', '.join(map(str, sorted(found)))})", foreground="#0a8f2a")
        else:
            ml_status.configure(text="NO models found (files must be named *_best_<RefScore>.joblib)", foreground="#b00020")

    tip(ttk.Button(mlrow, text="Browse...", command=pick_ml),
        "Choose the folder with the trained models (<Class>_best_<RefScore>.joblib).").pack(side="left")
    ml_status.pack(side="left", padx=10)
    ml_dir.trace_add("write", upd_ml)
    upd_ml()

    grow = ttk.Frame(tab1, padding=(10, 2))
    grow.pack(fill="x")
    ttk.Label(grow, text="Grades written into annotated files:").pack(side="left")
    gsrc = ttk.Combobox(grow, state="readonly", width=26, values=list(GRADE_SRC))
    gsrc.set(next(k for k, v in GRADE_SRC.items() if v == "ml"))
    tip(gsrc, "Which scores are written as @grade into the annotated files: ML scores or LLM scores. If that estimation is switched off for the run, the @grade values already in the annotation blocks stay unchanged.")
    gsrc.pack(side="left", padx=6)

    def write_now(src):
        d = folder.get()
        if not os.path.isdir(d):
            messagebox.showwarning("Exam folder", "Please select the exam folder first.")
            return
        if not messagebox.askyesno("Write grades", f"Replace the grades of ALL annotated files with the {src.upper()} scores "
                                   "from the newest Results/segment_scores_<date>.csv?\nManually edited grades are overwritten."):
            return
        try:
            n = Pipeline(load_config(), BASE_DIR, log=lambda m: q.put(("log", m))).apply_scores(d, src)
            fb.refresh()
            messagebox.showinfo("Write grades", f"{src.upper()} scores written into {n} annotated files.")
        except Exception as e:
            messagebox.showerror("Write grades", str(e))

    tip(ttk.Button(grow, text="Write ML scores", command=lambda: write_now("ml")),
        "Replace the grades of all annotated files with the ML scores of the last run.").pack(side="left", padx=(12, 4))
    tip(ttk.Button(grow, text="Write LLM scores", command=lambda: write_now("llm")),
        "Replace the grades of all annotated files with the LLM scores of the last run.").pack(side="left", padx=4)
    lang_var = tk.StringVar(value="java")
    lang_cb = ttk.Combobox(grow, state="readonly", width=6, textvariable=lang_var, values=["auto", "java", "cpp"])
    lang_cb.pack(side="right")
    ttk.Label(grow, text="PL:").pack(side="right", padx=(16, 2))
    tip(lang_cb, "Programming language of the exam (detected from the RefCode file extension; change it if it is wrong).")

    def detect_lang(*_):
        d = folder.get()
        if os.path.isdir(d):
            from proglang import exam_language
            lang_var.set(exam_language(d))

    folder.trace_add("write", detect_lang)

    btns = ttk.Frame(tab1, padding=10)
    btns.pack(fill="x")
    start = tip(ttk.Button(btns, text="Start assessment"), "Segment the student files and compute the selected scores for the whole exam.")
    stopb = tip(ttk.Button(btns, text="Stop", state="disabled", command=stop.set), "Stop after the files being processed now.")
    start.pack(side="left")
    stopb.pack(side="left", padx=8)
    tip(ttk.Button(btns, text="Export Excel", command=lambda: actions_mod.export_excel(root, folder.get(), "ai")),
        "Export the AI results (ML / LLM scores) of the exam to an Excel workbook.").pack(side="left", padx=(12, 2))
    bar = ttk.Progressbar(btns, length=240)
    bar.pack(side="left", padx=12)

    log = tk.Text(tab1, height=20, state="disabled", wrap="word")
    log.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    from browser import FileBrowser

    def export_final(d):
        cfg = load_config()
        cfg["default_ref"] = refcode.get().strip() or "RefCode"
        return Pipeline(cfg, BASE_DIR, log=lambda m: q.put(("log", m))).export_final(d)

    import actions

    fb = FileBrowser(nb, folder, export_final, os.path.join(BASE_DIR, "stats"),
                     on_excel=lambda d: actions.export_excel(root, d, "manual"),
                     on_mail=lambda d: actions.send_mails(root, d, "manual", load_config, BASE_DIR),
                     refcode_var=refcode)
    nb.add(fb, text="Manual Assessment")

    from tabs_extra import ModelSelectionTab, SettingsTab
    msel = ModelSelectionTab(nb, folder, ml_dir, lambda: Pipeline(load_config(), BASE_DIR, log=lambda m: q.put(("log", m))))
    nb.add(msel, text="Model Selection")
    nb.add(SettingsTab(nb, os.path.join(BASE_DIR, "appconfig.json"), root), text="LLM Settings")
    nb.bind("<<NotebookTabChanged>>", lambda e: msel.maybe_reload() if nb.select() == str(msel) else None)

    def poll():
        try:
            while True:
                kind, val = q.get_nowait()
                if kind == "log":
                    log.configure(state="normal")
                    log.insert("end", val + "\n")
                    log.see("end")
                    log.configure(state="disabled")
                elif kind == "progress":
                    bar.configure(maximum=max(val[1], 1), value=val[0])
                elif kind == "done":
                    start.configure(state="normal")
                    segbtn.configure(state="normal")
                    stopb.configure(state="disabled")
                    if val == "seg":
                        fb.refresh()
                    elif val:
                        fb.refresh()
                        messagebox.showinfo("Done", f"Results saved in:\n{val}")
        except queue.Empty:
            pass
        root.after(150, poll)

    def go():
        if not os.path.isdir(folder.get()):
            messagebox.showwarning("Exam folder", "Please select the exam folder first.")
            return
        try:
            cfg = load_config()
            cfg["default_ref"] = refcode.get().strip() or "RefCode"
            cfg["ml_models_dir"] = ml_dir.get().strip()
            cfg["apply_grades"] = GRADE_SRC[gsrc.get()]
            cfg["language"] = lang_var.get()
            cfg["segmentation"] = SEG_MODES[seg_cb.get()]
        except Exception as e:
            messagebox.showerror("appconfig.json", str(e))
            return
        if do_ml.get():
            from ml_scorer import scan_models
            if not scan_models(cfg["ml_models_dir"]) and not messagebox.askyesno(
                    "No ML models",
                    f"No *_best_<RefScore>.joblib models were found in:\n{cfg['ml_models_dir']}\n\n"
                    "ML scores will be empty. Continue anyway?"):
                return
        if cfg["apply_grades"] == "ml" and not do_ml.get() or cfg["apply_grades"] == "llm" and not do_llm.get():
            cfg["apply_grades"] = "none"      # source not computed in this run: keep the annotation grades
        if force.get() and not messagebox.askyesno(
                "Redo everything", "This overwrites annotated files, including any grades you edited by hand. Continue?"):
            return
        use_existing_v = use_existing.get()
        stop.clear()
        start.configure(state="disabled")
        stopb.configure(state="normal")

        def worker():
            out = None
            try:
                p = Pipeline(cfg, BASE_DIR, log=lambda m: q.put(("log", m)),
                             progress=lambda a, b: q.put(("progress", (a, b))), stop=stop)
                out = p.run(folder.get(), do_ml.get(), do_llm.get(), force.get(), use_existing_v)
            except Exception as e:
                q.put(("log", f"FAILED: {type(e).__name__}: {e}"))
            q.put(("done", out))

        threading.Thread(target=worker, daemon=True).start()

    def segment_students():
        if not os.path.isdir(folder.get()):
            messagebox.showwarning("Exam folder", "Please select the exam folder first.")
            return
        try:
            cfg = load_config()
            cfg["default_ref"] = refcode.get().strip() or "RefCode"
            cfg["language"] = lang_var.get()
            cfg["segmentation"] = SEG_MODES[seg_cb.get()]
        except Exception as e:
            messagebox.showerror("appconfig.json", str(e))
            return
        if not messagebox.askyesno(
                "Student Code Segmentation",
                f"Segment ALL original student files with '{seg_cb.get()}' and update the files in place?\n\n"
                "Existing assessment blocks, grades and feedback in them are replaced. A copy of each original is kept as "
                "backup/<file>.bak (only the first time)."):
            return
        stop.clear()
        start.configure(state="disabled")
        segbtn.configure(state="disabled")
        stopb.configure(state="normal")

        def worker():
            try:
                p = Pipeline(cfg, BASE_DIR, log=lambda m: q.put(("log", m)),
                             progress=lambda a, b: q.put(("progress", (a, b))), stop=stop)
                p.segment_originals(folder.get())
            except Exception as e:
                q.put(("log", f"FAILED: {type(e).__name__}: {e}"))
            q.put(("done", "seg"))

        threading.Thread(target=worker, daemon=True).start()

    segbtn.configure(command=segment_students)
    start.configure(command=go)
    poll()
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--cli":
        run_cli(sys.argv[2])
    else:
        run_gui()
