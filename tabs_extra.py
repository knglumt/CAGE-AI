"""Model Selection tab and LLM Settings tab of CAGE AI (Tkinter)."""
from __future__ import annotations

import json
import os
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable, Dict, List

import modelcat
from tooltip import tip

PRESETS = {
    "Gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "OpenAI": "https://api.openai.com/v1",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Local (Ollama)": "http://localhost:11434/v1",
    "Custom": "",
}
GEMINI_URL = PRESETS["Gemini"]


class ModelSelectionTab(ttk.Frame):
    """One row per segment of the exam; the model used for ML scoring defaults to the best model of its RefScore
    and can be replaced by any other model file of the ML folder, segment by segment."""

    def __init__(self, parent, folder: tk.StringVar, ml_dir: tk.StringVar, make_pipeline: Callable):
        super().__init__(parent, padding=10)
        self.folder, self.ml_dir, self.make_pipeline = folder, ml_dir, make_pipeline
        self.sel: Dict[str, str] = {}
        self.models: List[dict] = []
        self.best: Dict[int, str] = {}
        self.rows: Dict[str, tuple] = {}           # key 'Q1/2' -> (question, segment, refscore)
        self._loaded = ("", "")

        ttk.Label(self, wraplength=900, justify="left", text=(
            "ML scores use, for every segment, the best model trained for its RefScore. Select segments below and pick "
            "another model to use for them. Choices are saved in the exam folder (model_selection.json) and used by the "
            "next 'Start assessment'.")).pack(fill="x")
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(8, 4))
        tip(ttk.Button(bar, text="Reload", command=self.reload), "Re-read the exam folder and the model folder.").pack(side="left")
        self.info = ttk.Label(bar, text="")
        self.info.pack(side="left", padx=10)

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True)
        cols = ("question", "segment", "score", "model")
        self.tree = ttk.Treeview(mid, columns=cols, show="headings", selectmode="extended")
        for c, t, w in (("question", "Question", 90), ("segment", "Segment", 70), ("score", "RefScore", 70),
                        ("model", "Model used for ML scores", 560)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w" if c == "model" else "center")
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.tree.tag_configure("custom", foreground="#0b57d0")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        pick = ttk.Frame(self)
        pick.pack(fill="x", pady=(8, 0))
        ttk.Label(pick, text="Model for the selected segments:").pack(side="left")
        self.combo = ttk.Combobox(pick, state="readonly", width=52)
        tip(self.combo, "Models available for the selected segments (best = default choice of that RefScore).")
        self.combo.pack(side="left", padx=6)
        self.all_scores = tk.BooleanVar(value=False)
        ttk.Checkbutton(pick, text="also models of other RefScores (output is rescaled)", variable=self.all_scores,
                        command=self._on_select).pack(side="left")
        act = ttk.Frame(self)
        act.pack(fill="x", pady=6)
        tip(ttk.Button(act, text="Apply to selected", command=lambda: self.apply(False)), "Use the chosen model for the selected segments.").pack(side="left")
        tip(ttk.Button(act, text="Apply to all segments with the same RefScore", command=lambda: self.apply(True)), "Use the chosen model for every segment that has the same RefScore as the selected ones.").pack(side="left", padx=6)
        tip(ttk.Button(act, text="Back to best model (selected)", command=self.reset_selected), "Remove the choice for the selected segments: the best model of their RefScore is used again.").pack(side="left")
        tip(ttk.Button(act, text="Reset all", command=self.reset_all), "Remove all choices: every segment uses the best model of its RefScore.").pack(side="left", padx=6)
        self.opts: Dict[str, str] = {}

    # ------------------------------------------------------------ data
    def reload(self, quiet: bool = False):
        d, md = self.folder.get(), self.ml_dir.get()
        self.models = modelcat.list_models(md) if os.path.isdir(md) else []
        self.best = {m["score"]: m["file"] for m in self.models if m["best"]}
        self.tree.delete(*self.tree.get_children())
        self.rows.clear()
        if not os.path.isdir(d):
            self.info.configure(text="Select the exam folder in the AI Assessment tab first.")
            return
        try:
            qs = self.make_pipeline().discover(d)
        except Exception as e:  # noqa: BLE001
            self.info.configure(text=f"Cannot read the exam folder: {e}")
            return
        self.sel = {k: v for k, v in modelcat.load_selection(d).items()}
        for q in qs:
            ref = q.refs[q.default_ref]
            for s in ref.segments:
                key = f"{q.name}/{s.index}"
                self.rows[key] = (q.name, s.index, int(s.grade))
                self.tree.insert("", "end", iid=key, values=(q.name, s.index, int(s.grade), self._describe(key)))
        self._refresh_tags()
        self._loaded = (d, md)
        self.info.configure(text=f"{len(self.rows)} segments, {len(self.models)} model files "
                                 f"({len(self.best)} best models) in {md}")
        if not self.rows:
            self.info.configure(text="No segments found: the RefCode files need '/** ASSESSMENT ... @grade N pts */' blocks.")
        self._on_select()

    def maybe_reload(self):
        if (self.folder.get(), self.ml_dir.get()) != self._loaded:
            self.reload()

    def _describe(self, key: str) -> str:
        score = self.rows[key][2]
        f = self.sel.get(key)
        if f:
            ok = any(m["file"] == f for m in self.models)
            return f.replace(".joblib", "") + ("" if ok else "   (FILE NOT FOUND - default is used)")
        if score in self.best:
            return self.best[score].replace(".joblib", "") + "   (best, default)"
        if self.best:
            near = min(self.best, key=lambda k: (abs(k - score), k))
            return self.best[near].replace(".joblib", "") + f"   (default: nearest RefScore {near}, rescaled)"
        return "- no models -"

    def _refresh_tags(self):
        for key in self.rows:
            self.tree.item(key, values=(*self.rows[key], self._describe(key)),
                           tags=("custom",) if self.sel.get(key) else ())

    def _on_select(self, *_):
        keys = self.tree.selection()
        scores = {self.rows[k][2] for k in keys if k in self.rows}
        cands = [m for m in self.models if self.all_scores.get() or not scores or m["score"] in scores]
        self.opts = {}
        labels = []
        for m in cands:
            lab = f"{m['cls']}   [{'best' if m['best'] else 'tuned'}, RefScore {m['score']}]"
            self.opts[lab] = m["file"]
            labels.append(lab)
        self.combo.configure(values=labels)
        cur = {self.sel.get(k) for k in keys}
        if len(cur) == 1 and None not in cur:
            lab = next((l for l, f in self.opts.items() if f == next(iter(cur))), "")
            self.combo.set(lab)
        else:
            self.combo.set("")

    # ------------------------------------------------------------ actions
    def _save(self):
        try:
            modelcat.save_selection(self.folder.get(), self.sel)
        except OSError as e:
            messagebox.showerror("Model Selection", f"Cannot save the selection: {e}")
        self._refresh_tags()

    def apply(self, same_score: bool):
        f = self.opts.get(self.combo.get())
        keys = list(self.tree.selection())
        if not f or not keys:
            messagebox.showinfo("Model Selection", "Select one or more segments and a model first.")
            return
        if same_score:
            sc = {self.rows[k][2] for k in keys}
            keys = [k for k, r in self.rows.items() if r[2] in sc]
        for k in keys:
            self.sel[k] = f
        self._save()

    def reset_selected(self):
        for k in self.tree.selection():
            self.sel.pop(k, None)
        self._save()
        self._on_select()

    def reset_all(self):
        if self.sel and messagebox.askyesno("Model Selection", "Use the best model for every segment again?"):
            self.sel.clear()
            self._save()
            self._on_select()


class SettingsTab(ttk.Frame):
    """LLM provider settings - stored in appconfig.json. Every provider keeps its own address, key, model and SSL options
    (``llm_profiles``); the provider chosen in the box is the one used (its values are also written to the top-level keys)."""

    FIELDS = ("llm_url", "api_key", "model", "ssl_verify", "ca_bundle")
    DEFAULT_MODEL = {"Gemini": "gemini-3.8-flash", "OpenAI": "gpt-4o-mini", "OpenRouter": "", "Local (Ollama)": "", "Custom": ""}

    def __init__(self, parent, config_path: str, root: tk.Tk):
        super().__init__(parent, padding=16)
        self.path, self.root = config_path, root
        cfg = self._read()
        self.profiles: Dict[str, dict] = {k: dict(v) for k, v in (cfg.get("llm_profiles") or {}).items() if isinstance(v, dict)}
        url0 = cfg.get("llm_url") or PRESETS["Gemini"]
        self.provider = cfg.get("llm_provider") or next(
            (k for k, v in PRESETS.items() if v and v.rstrip("/") == url0.rstrip("/")), "Custom")
        if self.provider not in PRESETS:
            self.provider = "Custom"
        # the top-level values are the active profile
        self.profiles.setdefault(self.provider, {f: cfg.get(f) for f in self.FIELDS if cfg.get(f) is not None})

        self.url, self.key, self.model = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.verify, self.ca = tk.BooleanVar(value=True), tk.StringVar()
        self.temp = tk.StringVar(value=str(cfg.get("temperature", 0)))
        self.rpm = tk.StringVar(value=str(cfg.get("requests_per_minute", 20)))
        self.workers = tk.StringVar(value=str(cfg.get("llm_workers", 2)))

        ttk.Label(self, text="LLM settings", font=("TkDefaultFont", 11, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Label(self, text="Provider:").grid(row=1, column=0, sticky="w", pady=3)
        self.pre = ttk.Combobox(self, state="readonly", values=list(PRESETS), width=30)
        self.pre.grid(row=1, column=1, sticky="w", padx=6)
        tip(self.pre, "Choose the LLM provider. Each provider keeps its own address, key and model; switching the box loads "
                      "that provider's saved values. Press Save to store the changes.")
        self.pre.bind("<<ComboboxSelected>>", self._switch)
        ttk.Label(self, text="API address (URL):").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(self, textvariable=self.url, width=70).grid(row=2, column=1, columnspan=2, sticky="we", padx=6)
        ttk.Label(self, text="API key:").grid(row=3, column=0, sticky="w", pady=3)
        self.key_entry = ttk.Entry(self, textvariable=self.key, width=70, show="*")
        self.key_entry.grid(row=3, column=1, sticky="we", padx=6)
        show = tk.BooleanVar(value=False)
        ttk.Checkbutton(self, text="show", variable=show,
                        command=lambda: self.key_entry.configure(show="" if show.get() else "*")).grid(row=3, column=2, sticky="w")
        ttk.Label(self, text="Model:").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Entry(self, textvariable=self.model, width=40).grid(row=4, column=1, sticky="w", padx=6)
        ttk.Label(self, text="SSL:").grid(row=5, column=0, sticky="w", pady=3)
        ssl_row = ttk.Frame(self)
        ssl_row.grid(row=5, column=1, columnspan=2, sticky="w", padx=6)
        tip(ttk.Checkbutton(ssl_row, text="Verify SSL certificate", variable=self.verify),
            "Untick if the connection fails with 'self-signed certificate in certificate chain' (company gateways/proxies).").pack(side="left")
        ttk.Label(ssl_row, text="   CA file (.pem, optional):").pack(side="left")
        ttk.Entry(ssl_row, textvariable=self.ca, width=36).pack(side="left", padx=4)
        adv = ttk.Frame(self)
        adv.grid(row=6, column=0, columnspan=3, sticky="w", pady=(10, 0))
        for lab, var in (("Temperature", self.temp), ("Requests / minute (0 = no limit)", self.rpm), ("Parallel requests", self.workers)):
            ttk.Label(adv, text=lab + ":").pack(side="left", padx=(0, 3))
            ttk.Entry(adv, textvariable=var, width=6).pack(side="left", padx=(0, 14))
        btn = ttk.Frame(self)
        btn.grid(row=7, column=0, columnspan=3, sticky="w", pady=14)
        tip(ttk.Button(btn, text="Save", command=self.save), "Write these settings (for every provider) to appconfig.json; the chosen provider is used from the next run.").pack(side="left")
        tip(ttk.Button(btn, text="Test connection", command=self.test), "Send a tiny request with the values above to check the address, key and model (does not save).").pack(side="left", padx=8)
        self.status = ttk.Label(self, text="", wraplength=800, justify="left")
        self.status.grid(row=8, column=0, columnspan=3, sticky="w")
        ttk.Label(self, foreground="#666", wraplength=800, justify="left", text=(
            f"Saved to {config_path}. Keys are stored there in plain text - keep that file private. Changes apply to the "
            "next 'Start assessment'.")).grid(row=9, column=0, columnspan=3, sticky="w", pady=(10, 0))
        self.columnconfigure(1, weight=1)
        self.pre.set(self.provider)
        self._load(self.provider)

    # ---------------------------------------------------------------- profiles
    def _stash(self):
        self.profiles[self.provider] = {"llm_url": self.url.get().strip(), "api_key": self.key.get().strip(),
                                        "model": self.model.get().strip(), "ssl_verify": bool(self.verify.get()),
                                        "ca_bundle": self.ca.get().strip()}

    def _load(self, name: str):
        p = self.profiles.get(name, {})
        self.url.set(p.get("llm_url") or PRESETS.get(name, ""))
        self.key.set(p.get("api_key", ""))
        self.model.set(p.get("model") if p.get("model") is not None else self.DEFAULT_MODEL.get(name, ""))
        self.verify.set(bool(p.get("ssl_verify", True)))
        self.ca.set(p.get("ca_bundle", ""))

    def _switch(self, _e=None):
        self._stash()
        self.provider = self.pre.get()
        self._load(self.provider)
        self.status.configure(text=f"Loaded the settings of {self.provider} (press Save to make it the active provider).",
                              foreground="#444")

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    def _num(self, var, cast, default):
        try:
            return cast(var.get().strip())
        except ValueError:
            return default

    def values(self) -> dict:
        """Active provider values (top-level keys of appconfig.json)."""
        return {"llm_url": self.url.get().strip(), "api_key": self.key.get().strip(), "model": self.model.get().strip(),
                "temperature": self._num(self.temp, float, 0), "requests_per_minute": self._num(self.rpm, float, 20),
                "llm_workers": max(1, self._num(self.workers, int, 2)),
                "ssl_verify": bool(self.verify.get()), "ca_bundle": self.ca.get().strip()}

    def save(self):
        self._stash()
        cfg = self._read()
        cfg.update(self.values())
        cfg["llm_provider"] = self.provider
        cfg["llm_profiles"] = self.profiles
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, indent=2, ensure_ascii=False)
        except OSError as e:
            messagebox.showerror("Settings", f"Cannot write {self.path}: {e}")
            return
        self.status.configure(text=f"Saved. {self.provider} is the active provider.", foreground="#0a8f2a")

    def test(self):
        from llm_client import LLMClient
        cfg = self._read()
        cfg.update(self.values())
        cfg.update({"max_retries": 1, "timeout_seconds": 30, "requests_per_minute": 0})
        self.status.configure(text="Testing...", foreground="#444")

        def work():
            try:
                out = LLMClient(cfg).chat("You are a connection test.", "Reply with the single word OK.")
                res = (f"Connection works. The model answered: {out.strip()[:80]}", "#0a8f2a")
            except Exception as e:  # noqa: BLE001
                res = (f"Failed: {type(e).__name__}: {str(e)[:300]}", "#b00020")
            self.root.after(0, lambda: self.status.configure(text=res[0], foreground=res[1]))

        threading.Thread(target=work, daemon=True).start()
