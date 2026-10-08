"""Shared dialogs for 'Export Excel' and 'Send Mails' (used by both the AI and the Manual assessment tab)."""
from __future__ import annotations

from tooltip import tip
import os
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk


def export_excel(parent, exam_dir: str, mode: str, before=None):
    if not exam_dir or not os.path.isdir(exam_dir):
        messagebox.showwarning("Exam folder", "Select the exam folder first.")
        return
    try:
        if before:
            before()
        try:
            import openpyxl  # noqa: F401
        except ModuleNotFoundError:
            if not messagebox.askyesno("Excel export", "The 'openpyxl' package is needed for Excel export but is not "
                                       "installed.\n\nInstall it now (pip install openpyxl)?"):
                return
            import subprocess
            import sys
            r = subprocess.run([sys.executable, "-m", "pip", "install", "openpyxl"], capture_output=True, text=True)
            if r.returncode != 0:
                messagebox.showerror("Excel export", "Installation failed:\n" + (r.stderr or r.stdout)[-600:] +
                                     "\n\nRun manually:  python -m pip install openpyxl")
                return
            import importlib
            importlib.invalidate_caches()
        from exporter import export_excel as run
        path = run(exam_dir, mode)
        messagebox.showinfo("Excel export", f"Excel file generated successfully:\n{path}")
    except Exception as e:
        messagebox.showerror("Excel export", f"{type(e).__name__}: {e}")


def send_mails(parent, exam_dir: str, mode: str, load_config, base_dir: str, before=None):
    if not exam_dir or not os.path.isdir(exam_dir):
        messagebox.showwarning("Exam folder", "Select the exam folder first.")
        return
    try:
        cfg = load_config()
    except Exception as e:
        messagebox.showerror("appconfig.json", str(e))
        return
    from mailer import read_roster
    roster = read_roster(exam_dir, base_dir)
    if not roster:
        messagebox.showwarning("student_mails.txt", "student_mails.txt (lines: StudentID,email) was not found in the "
                               "exam folder or the app folder.")
        return

    win = tk.Toplevel(parent)
    win.title("Send Mails - " + ("AI assessment" if mode == "ai" else "Manual assessment"))
    win.geometry("680x500")
    top = ttk.Frame(win, padding=8)
    top.pack(fill="x")
    ttk.Label(top, text="Exam name (mail subject):").grid(row=0, column=0, sticky="w")
    subj = tk.StringVar(value=os.path.basename(os.path.normpath(exam_dir)))
    ttk.Entry(top, textvariable=subj, width=40).grid(row=0, column=1, padx=6, sticky="we")
    dry = tk.BooleanVar(value=False)
    ttk.Checkbutton(top, text="Dry run (do not send, only list recipients)", variable=dry).grid(row=1, column=0, columnspan=2, sticky="w")
    what = ("AI estimates (ML and LLM scores per segment)" if mode == "ai" else "final grades from the annotated files")
    ttk.Label(top, text=f"{len(roster)} students in student_mails.txt. Each mail contains {what}, the annotated code and the "
                        "reference code.", wraplength=600, foreground="#555").grid(row=2, column=0, columnspan=2, sticky="w", pady=4)
    var = tk.StringVar(value="Annotated Files")
    ttk.Label(top, text="Files to send:").grid(row=3, column=0, sticky="w")
    vcb = ttk.Combobox(top, state="readonly", width=24, textvariable=var, values=["Annotated Files", "Student Files"])
    vcb.grid(row=3, column=1, sticky="w", padx=6)
    tip(vcb, "Annotated Files: the annotated code with the assessment blocks (Assessment/<ID>_annotated.txt).\n"
             "Student Files: the original student files as submitted/graded in the question folders.")
    log = tk.Text(win, state="disabled", height=14, font=("TkFixedFont", 10))
    log.pack(fill="both", expand=True, padx=8)
    bar = ttk.Progressbar(win)
    bar.pack(fill="x", padx=8, pady=4)
    q: "queue.Queue" = queue.Queue()
    stop = threading.Event()
    btn = ttk.Button(top, text="Send")
    tip(btn, "Send the e-mails now (one per student, with a pause between messages).")
    btn.grid(row=0, column=2, padx=6)
    stopb = ttk.Button(top, text="Stop", state="disabled", command=stop.set)
    tip(stopb, "Stop sending after the current message.")
    stopb.grid(row=1, column=2, padx=6)

    def put(m):
        log.configure(state="normal")
        log.insert("end", m + "\n")
        log.see("end")
        log.configure(state="disabled")

    def poll():
        try:
            while True:
                k, v = q.get_nowait()
                if k == "log":
                    put(v)
                elif k == "prog":
                    bar.configure(maximum=max(v[1], 1), value=v[0])
                elif k == "done":
                    btn.configure(state="normal")
                    stopb.configure(state="disabled")
                    sent, skipped, failed = v
                    put(f"\n{len(sent)} emails {'listed (dry run)' if dry.get() else 'have been sent'}, "
                        f"{len(skipped)} skipped, {len(failed)} failed.")
                elif k == "error":
                    btn.configure(state="normal")
                    stopb.configure(state="disabled")
                    put("ERROR: " + v)
                    messagebox.showerror("Send Mails", v, parent=win)
        except queue.Empty:
            pass
        if win.winfo_exists():
            win.after(150, poll)

    def go():
        if not subj.get().strip():
            messagebox.showwarning("Subject", "Enter the exam name.", parent=win)
            return
        if not dry.get() and not messagebox.askyesno("Confirmation", "Are you sure to email assessment details to all students?", parent=win):
            return
        stop.clear()
        btn.configure(state="disabled")
        stopb.configure(state="normal")
        if before:
            try:
                before()
            except Exception as e:
                put(f"(could not refresh final scores: {e})")

        subject_text, dry_run = subj.get().strip(), dry.get()
        variant = "student" if var.get() == "Student Files" else "annotated"   # read Tk variables on the main thread

        def worker():
            try:
                from mailer import send_all
                res = send_all(cfg, exam_dir, base_dir, subject_text, mode, dry_run, variant=variant,
                               log=lambda m: q.put(("log", m)), progress=lambda a, b: q.put(("prog", (a, b))), stop=stop)
                q.put(("done", res))
            except Exception as e:
                q.put(("error", f"{type(e).__name__}: {e}"))
        threading.Thread(target=worker, daemon=True).start()

    btn.configure(command=go)
    poll()
