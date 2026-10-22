"""Parsing of RefCode / annotated student files that contain /** ASSESSMENT ... */ blocks."""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

MARKER_RE = re.compile(r"/\*\*\s*ASSESSMENT\b.*?\*/", re.S | re.I)
GRADE_RE = re.compile(r"@grade\s*[:=]?\s*(-?\d+(?:\.\d+)?)", re.I)
FEEDBACK_RE = re.compile(r"@feedback[ \t]*(.*?)(?:\n\s*\*\s*@|\*/)", re.S | re.I)
TAG_RE = re.compile(r"^\s*/\*\s*(RefCode\w*)\s*\*/", re.I)


@dataclass
class Segment:
    index: int          # 1-based
    grade: float        # points written in the marker
    feedback: str
    code: str


def _num(x: float):
    return int(x) if float(x).is_integer() else x


def atomic_write(path: str, data, encoding: str = "utf-8") -> None:
    """Write via a temp file + os.replace, so readers never see a half-written file. Text is written in text mode
    (platform line endings, as open(path, "w") did); bytes are written unchanged."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        if isinstance(data, bytes):
            with open(tmp, "wb") as fh:
                fh.write(data)
        else:
            with open(tmp, "w", encoding=encoding) as fh:
                fh.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def read_text(path: str) -> str:
    """Text of a source file: UTF-8 (BOM removed), else Windows-1254 (Turkish) / Latin-1 as exported by the exam system."""
    with open(path, "rb") as fh:
        data = fh.read()
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_segments(text: str) -> Tuple[str, List[Segment]]:
    """Return (preamble, segments). A segment is the code that follows a marker up to the next marker."""
    matches = list(MARKER_RE.finditer(text))
    preamble = text[: matches[0].start()] if matches else text
    segs: List[Segment] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        code = text[m.end():end]
        code = re.sub(r"\A(?:[ \t]*\n)+", "", code).rstrip()
        g = GRADE_RE.search(m.group(0))
        f = FEEDBACK_RE.search(m.group(0))
        segs.append(Segment(
            index=i + 1,
            grade=_num(float(g.group(1))) if g else 0,
            feedback=(f.group(1).strip().strip("*").strip() if f else ""),
            code=code,
        ))
    return preamble, segs


WARNING_RE = re.compile(r"(?m)^[ \t]*//[ \t]*WARNING!.*\n?")


def strip_markers(text: str) -> str:
    """Remove assessment blocks (and '// WARNING!' violation lines added by the grading editor)."""
    return WARNING_RE.sub("", MARKER_RE.sub("", text))


def clean_code(code: str) -> str:
    """Code fragment with grader leftovers removed (assessment blocks, '// WARNING!' lines) - what ML/LLM may see."""
    code = strip_markers(code).strip("\n")
    return "" if not re.sub(r"[\s{}]", "", code) else code      # only braces left = nothing written for the segment


def reset_markers(text: str) -> str:
    """Replace the score and feedback of every assessment block by '@grade 0 pts' and an empty feedback."""
    return MARKER_RE.sub("/** ASSESSMENT\n * @grade 0 pts\n * @feedback\n */", WARNING_RE.sub("", text))


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def get_ref_tag(student_text: str) -> Optional[str]:
    """/*RefCode2*/ on the first non-empty line -> 'RefCode2'."""
    for line in student_text.splitlines():
        if line.strip() and not line.strip().startswith("// WARNING!"):
            m = TAG_RE.match(line)
            return m.group(1) if m else None
    return None


def strip_fences(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```[\w+-]*\n(.*?)\n?```$", t, re.S)
    return m.group(1) if m else text


def student_id_from_file(fname: str) -> str:
    stem = os.path.splitext(fname)[0]
    m = re.match(r"^(S\d+)", stem, re.I)
    return m.group(1).upper() if m else stem


def set_grade(text: str, index: int, value) -> str:
    """Return text with the @grade of the index-th (1-based) ASSESSMENT block set to value."""
    ms = list(MARKER_RE.finditer(text))
    m = ms[index - 1]
    block = m.group(0)
    g = GRADE_RE.search(block)
    v = str(_num(float(value)))
    if g:
        new = block[:g.start(1)] + v + block[g.end(1):]
    else:
        new = re.sub(r"(ASSESSMENT[^\n]*)", lambda x: x.group(1) + f"\n * @grade {v} pts", block, count=1, flags=re.I)
    return text[:m.start()] + new + text[m.end():]


# ----------------------------------------------------------------------------- grading-editor helpers
CONTROL_RE = re.compile(r"\b(if|else\s*if|else|for|while|do|switch|case|try|catch|finally|goto|throw)\b.*\{")


def matching_brace(text: str, open_pos: int) -> int:
    bal = 1
    for i in range(open_pos + 1, len(text)):
        c = text[i]
        if c == "{":
            bal += 1
        elif c == "}":
            bal -= 1
            if bal == 0:
                return i
    return -1


def _brace_pairs(text: str) -> dict:
    """{open offset: close offset} for every '{' in one pass (same pairing as matching_brace)."""
    pairs, stack = {}, []
    for i, c in enumerate(text):
        if c == "{":
            stack.append(i)
        elif c == "}" and stack:
            pairs[stack.pop()] = i
    return pairs


def control_body_ranges(text: str):
    """(open_brace, close_brace) offsets of if/for/while/... bodies."""
    out, pairs = [], None
    for m in CONTROL_RE.finditer(text):
        o = text.find("{", m.start())
        if o >= 0:
            if pairs is None:
                pairs = _brace_pairs(text)
            out.append((o, pairs.get(o, len(text))))
    return out


def in_control_body(text: str, offset: int, ranges=None) -> bool:
    return any(o < offset < c for o, c in (ranges if ranges is not None else control_body_ranges(text)))


def markers_in_control_bodies(text: str) -> int:
    rg = control_body_ranges(text)
    return sum(1 for m in MARKER_RE.finditer(text) if in_control_body(text, m.start(), rg))


EXTERNAL_DS_RE = re.compile(
    r"\b(ArrayList|LinkedList|Vector|Queue|Deque|PriorityQueue|TreeSet|HashSet|LinkedHashSet|TreeMap|HashMap|LinkedHashMap|"
    r"std\s*::\s*(vector|list|deque|queue|priority_queue|set|multiset|map|multimap|unordered_set|unordered_map))\b")
MODIFY_RES = [re.compile(p) for p in (
    r"\w+\s*\[\s*\w+\s*\]\s*=\s*[^=]", r"\.push\s*\(", r"\.pop\s*\(", r"\.add\s*\(",
    r"\.remove\s*\(", r"\.put\s*\(", r"\.clear\s*\(", r"\.set\s*\(")]


def violation_header(code: str) -> str:
    """'// WARNING!' lines to prepend when forbidden data structures / collection modifications are used."""
    if "// WARNING!" in code:
        return ""
    h = ""
    if EXTERNAL_DS_RE.search(code):
        h += "// WARNING! Use of external data structures other than stack is forbidden!\n"
    if any(r.search(code) for r in MODIFY_RES):
        h += "// WARNING! Modifying arrays or collection values is not allowed!\n"
    return h


def valid_grade_lines(text: str) -> bool:
    """Every @grade line must carry a number (original CAGE audit rule)."""
    for line in text.splitlines():
        if "@grade" in line and not re.search(r"@grade\s+\d+", line):
            return False
    return True


DEFAULT_REF = "RefCode"   # the "RefCode" box of the GUI: reference used when a student file has no /*RefCodeN*/ tag


def choose_ref_key(refs: dict, tag, default_ref=None) -> str:
    """Pick the reference: the student's tag wins, else the default (exact name, then a name containing it)."""
    if tag and tag.lower() in refs:
        return tag.lower()
    d = (default_ref or DEFAULT_REF or "refcode").lower().strip()
    if d in refs:
        return d
    for k in sorted(refs):
        if d in k:
            return k
    return "refcode" if "refcode" in refs else sorted(refs)[0]


def list_ref_files(qdir: str):
    out = {}
    for f in sorted(os.listdir(qdir)):
        stem = os.path.splitext(f)[0]
        if stem.lower().startswith("refcode") and os.path.isfile(os.path.join(qdir, f)):
            out[stem.lower()] = os.path.join(qdir, f)
    return out


def ref_for_annotated(annotated_path: str):
    """(ref_name, [Segment]) of the reference used for an Assessment/<ID>_annotated.txt file, or (None, [])."""
    adir = os.path.dirname(annotated_path)
    qdir = os.path.dirname(adir)
    sid = os.path.basename(annotated_path)[: -len("_annotated.txt")]
    refs = list_ref_files(qdir)
    if not refs:
        return None, []
    tag = None
    for f in os.listdir(qdir):
        if student_id_from_file(f) == sid and re.match(r"^S\d+", f, re.I) and os.path.isfile(os.path.join(qdir, f)):
            tag = get_ref_tag(read_text(os.path.join(qdir, f)))
            break
    p = refs[choose_ref_key(refs, tag)]
    return os.path.splitext(os.path.basename(p))[0], ref_segments(p)


def ref_for_text(qdir: str, student_text: str):
    """(ref_name, [Segment]) of the reference a student's code is graded against (its /*RefCodeN*/ tag, else the default)."""
    refs = list_ref_files(qdir)
    if not refs:
        return None, []
    p = refs[choose_ref_key(refs, get_ref_tag(student_text))]
    return os.path.splitext(os.path.basename(p))[0], ref_segments(p)


_REF_CACHE: dict = {}


def ref_segments(path: str) -> List[Segment]:
    """Segments of a reference file, re-parsed only when the file changes."""
    try:
        st = os.stat(path)
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return []
    hit = _REF_CACHE.get(path)
    if hit and hit[0] == key:
        return hit[1]
    segs = parse_segments(read_text(path))[1]
    _REF_CACHE[path] = (key, segs)
    return segs
