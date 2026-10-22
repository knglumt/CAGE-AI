"""Rule-based segmentation of a student method - a Python port of the QuestionSplitter project
(Splitter.java, CodeAssessment.java, LineCalculator.java, WeightedCalculator.java).

Idea (unchanged from the Java code):
  1. `split_candidates` walks the student code line by line and lists the lines where a new segment
     could start (statement boundaries, nested blocks are kept together).
  2. `best_splits` tries every way to choose as many of those lines as the reference has segments and
     keeps the one with the best score (LineCalculator: the segment lengths are as close as possible to
     the reference segment lengths; WeightedCalculator: counts if/while/for lines).
  3. `annotate` inserts one /** ASSESSMENT ... */ block before each chosen line.

The student code is expected to be one method: first line = signature, last line = closing brace.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from segments import Segment, parse_segments, squash, strip_markers, MARKER_RE, TAG_RE

OPEN, CLOSE, STATEMENT = "OPEN", "CLOSE", "STATEMENT"
MAX_LEAVES = 400_000          # safety cap of the exhaustive search (Java has none)


class SplitError(Exception):
    """The rule-based splitter cannot segment this file (unbalanced braces, too few lines, ...)."""


def to_lines(text: str) -> List[str]:
    lines = re.split(r"\r\n|\n|\r", text)
    if lines and lines[-1] == "":
        lines.pop()
    return lines


# ----------------------------------------------------------------------------- Splitter.java
def _create_commands(lines: List[str]) -> List[Tuple[str, int]]:
    if len(lines) < 3:
        raise SplitError("code is too short")
    commands: List[Tuple[str, int]] = []
    i = 1
    if lines[i].strip() == "{":
        i += 1
    while i < len(lines) - 1:
        ln = lines[i]
        if "}" in ln:
            commands.append((CLOSE, i))
        if "{" in ln:
            if ln.strip() == "{":
                if not commands:
                    raise SplitError(f"line {i + 1}: '{{' without a preceding statement")
                commands.pop()
                commands.append((OPEN, i - 1))
            else:
                commands.append((OPEN, i))
        elif ln != "" and "}" not in ln:
            commands.append((STATEMENT, i))
        i += 1
    return commands


def _solve(cur: int, commands, split_lines: List[int]) -> int:
    tmp: List[int] = []
    i = cur + 1
    while i < len(commands):
        kind = commands[i][0]
        if kind == CLOSE:
            if len(tmp) > 1:
                for x in tmp:
                    if x != -1:
                        split_lines.append(x)
                split_lines.append(commands[cur][1])
            return i
        elif kind == OPEN:
            i = _solve(i, commands, split_lines)
            if i == -1:
                raise SplitError("braces are not properly nested")
            tmp.append(-1)
        else:
            tmp.append(commands[i][1])
        i += 1
    return -1


def split_candidates(lines: List[str]) -> List[int]:
    """Lines (0-based) where a segment may start - Splitter.split."""
    split_lines = [0]
    commands = _create_commands(lines)
    opens = sum(1 for c in commands if c[0] == OPEN)
    closes = sum(1 for c in commands if c[0] == CLOSE)
    if opens != closes:
        raise SplitError(f"braces do not match ({opens} '{{' vs {closes} '}}')")
    i = 0
    while i < len(commands):
        if commands[i][0] == OPEN:
            i = _solve(i, commands, split_lines)
            if i == -1:
                raise SplitError("braces are not properly nested")
        else:
            split_lines.append(commands[i][1])
        i += 1
    split_lines.sort()
    return split_lines


# ----------------------------------------------------------------------------- calculators
def ref_line_lists(ref_text: str) -> List[List[str]]:
    """Lines of every reference segment (the lines after each assessment block), as PointCalculator reads them."""
    ms = list(MARKER_RE.finditer(ref_text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(ref_text)
        chunk = ref_text[m.end():end]
        chunk = re.sub(r"\A[ \t]*(\r\n|\n|\r)", "", chunk, count=1)      # rest of the line that closes the block
        out.append(to_lines(chunk) if chunk else [])
    return out


class LineCalculator:
    """Segment lengths should match the reference segment lengths (higher = better, 0 = identical)."""

    def __init__(self, ref_lists: List[List[str]]):
        self.ref = ref_lists

    def size(self) -> int:
        return len(self.ref)

    def calculate(self, splits: List[int], file: List[str]) -> float:
        total = 0.0
        for i in range(len(splits) - 1):
            total -= abs((splits[i + 1] - splits[i]) - len(self.ref[i]))
        total -= abs((len(file) - splits[-1]) - len(self.ref[len(splits) - 1]))
        for i in range(len(splits), len(self.ref)):
            total -= len(self.ref[i])
        return total


class WeightedCalculator:
    """if / while / for lines of a student segment count when the reference segment has such lines too."""

    def __init__(self, ref_lists: List[List[str]], if_w=1.0, while_w=1.0, for_w=1.0, stmt_w=1.0):
        self.ref = ref_lists
        self.w = (if_w, while_w, for_w, stmt_w)
        self.map: Dict[int, Dict[int, int]] = {}
        for i, seg in enumerate(ref_lists):
            d: Dict[int, int] = {}
            for ln in seg:
                k = 0 if "if" in ln else 1 if "while" in ln else 2 if "for" in ln else None
                if k is not None:
                    d[k] = d.get(k, 0) + 1
            self.map[i] = d

    def size(self) -> int:
        return len(self.ref)

    def _part(self, seg_index: int, lines: List[str]) -> float:
        total = 0.0
        cnt = [0, 0, 0]
        for ln in lines:
            k = 0 if "if" in ln else 1 if "while" in ln else 2 if "for" in ln else None
            if k is None:
                total += self.w[3]
            else:
                cnt[k] += 1
                if self.map.get(seg_index, {}).get(k, 0) >= cnt[k]:
                    total += self.w[k]
        return total

    def calculate(self, splits: List[int], file: List[str]) -> float:
        total = 0.0
        for i in range(len(splits) - 1):
            total += self._part(i, file[splits[i]:splits[i + 1]])
        total += self._part(len(splits) - 1, file[splits[-1]:])
        return total


# ----------------------------------------------------------------------------- CodeAssessment.java
def best_splits(lines: List[str], calc) -> Tuple[List[int], float]:
    """Exhaustive search of the best split lines (same enumeration order and tie-breaking as the Java code)."""
    poss = split_candidates(lines)
    pos_index = {v: j for j, v in enumerate(poss)}      # duplicates map to their last index, as in Java
    n_ref = calc.size()
    best: List = [None, float("-inf")]
    leaves = [0]

    def backtrack(splits: List[int]):
        start = pos_index[splits[-1]] + 1 if splits else 0
        cands = poss[start:]
        if not cands or n_ref == len(splits):
            leaves[0] += 1
            if leaves[0] > MAX_LEAVES:
                raise SplitError(f"too many split combinations (> {MAX_LEAVES}); use the LLM segmentation for this file")
            sc = calc.calculate(splits, lines)
            if best[1] < sc:
                best[0], best[1] = list(splits), sc
            return
        for c in cands:
            splits.append(c)
            backtrack(splits)
            splits.pop()

    backtrack([])
    if best[0] is None:
        raise SplitError("no split found")
    return best[0], best[1]


# ----------------------------------------------------------------------------- annotation
MARKER = ["/** ASSESSMENT", " * @grade 0 pts", " * @feedback", " */"]


def annotate(student_text: str, ref_text: str, cfg: Optional[dict] = None) -> str:
    """Student code with one assessment block per reference segment, placed by the QuestionSplitter logic.
    Raises SplitError when the code cannot be split."""
    cfg = cfg or {}
    text = strip_markers(student_text)
    lines = to_lines(text)
    tag = None
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and TAG_RE.match(lines[0]):
        tag = lines.pop(0)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    # Blank lines are ignored by the algorithm (lines that only hold spaces would otherwise count as statements
    # and could become empty segments); the split points are mapped back to the real lines afterwards.
    full = lines
    keep = [i for i, l in enumerate(full) if l.strip()]
    lines = [full[i] for i in keep]
    ref_lists = [[l for l in seg if l.strip()] for seg in ref_line_lists(ref_text)]
    n = len(ref_lists)
    if n == 0:
        raise SplitError("the reference has no segments")
    if str(cfg.get("splitter_calculator", "line")).lower() == "weighted":
        w = cfg.get("splitter_weights") or {}
        calc = WeightedCalculator(ref_lists, w.get("if", 1.0), w.get("while", 1.0), w.get("for", 1.0), w.get("statement", 1.0))
    else:
        calc = LineCalculator(ref_lists)
    method = str(cfg.get("splitter_method", "smart")).lower()
    if method == "classic":
        try:
            splits, score = best_splits(lines, calc)
        except IndexError as e:                 # Java would throw IndexOutOfBounds on the same inputs
            raise SplitError(f"unexpected code layout ({e})")
        if len(splits) != n:
            raise SplitError(f"only {len(splits)} split points for {n} reference segments")
        first_body = 2 if len(lines) > 1 and lines[1].strip() == "{" else 1
        pos = [max(s, first_body) for s in splits]      # the first segment starts after the signature, not before it
        if len(set(pos)) != len(pos):
            raise SplitError("split points collide")
    else:                                               # improved: empty segments allowed (blocks are stacked)
        import smartsplit
        masked = smartsplit.mask_comments(lines)
        off = smartsplit.method_start(masked, smartsplit.ref_method_name(ref_text))   # >0: method inside a class / after helpers
        cuts, _end = smartsplit.smart_cuts(masked[off:], [smartsplit.mask_comments(s) for s in ref_lists], cfg,
                                           smartsplit.ref_preamble(ref_text))
        pos = [p + off for p in cuts]
    pos = [keep[p] if p < len(keep) else len(full) for p in pos]     # back to the real line numbers
    out: List[str] = []
    prev = 0
    for p in pos:
        out.extend(full[prev:p])
        out.extend(MARKER)
        prev = p
    out.extend(full[prev:])
    result = "\n".join(([tag] if tag else []) + out) + "\n"
    if len(parse_segments(result)[1]) != n or squash(strip_markers(result)) != squash(text):
        raise SplitError("internal check failed (code changed)")
    return result
