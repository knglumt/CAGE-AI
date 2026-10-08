"""Catalogue of the ML model files in a folder (light module: no pandas / sklearn imports, used by the GUI)."""
from __future__ import annotations

import glob
import os
import re
from typing import Dict, List


def list_models(directory: str) -> List[Dict]:
    """Every *.joblib named <Class>_best_<RefScore>.joblib (the best model of a RefScore) or <Class>_<RefScore>.joblib.

    -> [{'file', 'cls', 'score', 'best'}], sorted by score, best first."""
    out = []
    for p in glob.glob(os.path.join(directory, "*.joblib")):
        f = os.path.basename(p)
        m = re.match(r"^(?P<cls>.+?)_(?P<best>best_)?(?P<score>\d+)\.joblib$", f)
        if m:
            out.append({"file": f, "cls": m.group("cls"), "score": int(m.group("score")), "best": bool(m.group("best"))})
    out.sort(key=lambda d: (d["score"], not d["best"], d["cls"]))
    return out


def best_models(directory: str) -> Dict[int, str]:
    """{RefScore: file name of its best model}."""
    return {d["score"]: d["file"] for d in list_models(directory) if d["best"]}


def label(d: Dict) -> str:
    return f"{d['cls']} ({'best' if d['best'] else 'tuned'}, RefScore {d['score']})"


SELECTION_FILE = "model_selection.json"


def load_selection(exam_dir: str) -> Dict[str, str]:
    """{'Q1/2': model file} chosen for single segments of an exam (empty = best model of each RefScore)."""
    import json
    try:
        with open(os.path.join(exam_dir, SELECTION_FILE), encoding="utf-8") as fh:
            d = json.load(fh)
        return {str(k): str(v) for k, v in d.items() if v}
    except (OSError, ValueError):
        return {}


def save_selection(exam_dir: str, sel: Dict[str, str]) -> None:
    import json
    p = os.path.join(exam_dir, SELECTION_FILE)
    sel = {k: v for k, v in sel.items() if v}
    if not sel:
        if os.path.exists(p):
            os.remove(p)
        return
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(sel, fh, indent=2, ensure_ascii=False)
