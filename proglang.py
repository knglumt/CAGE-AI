"""Programming-language detection (java / cpp) - no heavy imports, so the GUI can use it."""
from __future__ import annotations

import os
import re
from typing import Optional

_CPP_HINTS = [r"#\s*include", r"\bstd\s*::", r"\busing\s+namespace\b", r"\bcout\b", r"\bcin\b", r"\bendl\b",
              r"->", r"\bnullptr\b", r"\bvector\s*<", r"\btemplate\s*<", r"\bdelete\b", r"\bstruct\b",
              r"\bint\s+main\s*\(", r"\w::\w", r"\bunsigned\b", r"\bsizeof\b", r"\bprintf\s*\(", r"(?m)^\s*(?:int|void|bool)\s+\w+\s*\([^)]*&"]
_JAVA_HINTS = [r"\bpublic\s+(?:static\s+|final\s+|abstract\s+)*(?:class|interface|void|int|boolean|String)\b",
               r"\bSystem\.(?:out|err|in)\b", r"\bimport\s+java\.", r"\bString\s*\[\]", r"\bboolean\b", r"\bextends\b",
               r"\bimplements\b", r"@Override", r"\bnew\s+\w+\s*<", r"\.length\b", r"\bfinal\s+\w+", r"\bnull\b",
               r"\bArrayList\s*<", r"\.equals\s*\(", r"\bprivate\s+\w+", r"\bString\b"]


def detect_language(code: str, hint: str = "auto", path: Optional[str] = None) -> str:
    """'java' or 'cpp'. Order: explicit config hint, then the file extension, then the code itself."""
    h = (hint or "auto").lower()
    if h in ("java", "cpp", "c++"):
        return "cpp" if h in ("cpp", "c++") else "java"
    if path:
        ext = language_from_ext(path)
        if ext:
            return ext
    c = sum(len(re.findall(p, code)) for p in _CPP_HINTS)
    j = sum(len(re.findall(p, code)) for p in _JAVA_HINTS)
    return "cpp" if c > j else "java"


def language_from_ext(path: str) -> Optional[str]:
    p = path.lower()
    if p.endswith(".java"):
        return "java"
    if p.endswith((".cpp", ".cc", ".cxx", ".h", ".hpp")):
        return "cpp"
    return None




def exam_language(exam_dir: str, hint: str = "auto") -> str:
    """Language of an exam folder, taken from the RefCode files (extension first, then their content)."""
    votes = {"java": 0, "cpp": 0}
    try:
        for d in sorted(os.listdir(exam_dir)):
            p = os.path.join(exam_dir, d)
            if not os.path.isdir(p):
                continue
            for fn in sorted(os.listdir(p)):
                if fn.lower().startswith("refcode") and os.path.isfile(os.path.join(p, fn)):
                    txt = open(os.path.join(p, fn), encoding="utf-8", errors="replace").read()
                    votes[detect_language(txt, hint, fn)] += 1
    except OSError:
        pass
    return "cpp" if votes["cpp"] > votes["java"] else "java"
