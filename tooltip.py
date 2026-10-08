"""Hover hints for Tkinter widgets:  tip(widget, "text")  (returns the widget, so it can be chained)."""
from __future__ import annotations

import tkinter as tk


class _Tip:
    def __init__(self, widget, text: str, delay: int = 450):
        self.w, self.text, self.delay = widget, text, delay
        self.win = None
        self.job = None
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._leave, add="+")
        widget.bind("<ButtonPress>", self._leave, add="+")

    def _enter(self, _e=None):
        self._cancel()
        self.job = self.w.after(self.delay, self._show)

    def _cancel(self):
        if self.job:
            try:
                self.w.after_cancel(self.job)
            except tk.TclError:
                pass
            self.job = None

    def _show(self):
        self.job = None
        if self.win is not None or not self.text:
            return
        try:
            x, y = self.w.winfo_pointerx() + 14, self.w.winfo_pointery() + 16
            self.win = tk.Toplevel(self.w)
            self.win.wm_overrideredirect(True)
            self.win.wm_geometry(f"+{x}+{y}")
            tk.Label(self.win, text=self.text, justify="left", background="#ffffe0", foreground="#222",
                     relief="solid", borderwidth=1, wraplength=380, padx=5, pady=3).pack()
        except tk.TclError:
            self.win = None

    def _leave(self, _e=None):
        self._cancel()
        if self.win is not None:
            try:
                self.win.destroy()
            except tk.TclError:
                pass
            self.win = None


def tip(widget, text: str):
    _Tip(widget, text)
    return widget
