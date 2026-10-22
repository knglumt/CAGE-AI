"""Improved rule-based segmentation (default).

Differences to the classic QuestionSplitter port (splitter.py):
  * segments may be EMPTY: when a student has nothing for a segment, its block is stacked directly in front of
    the block of the next segment, at the place where the code of that next segment starts (a student that
    wrote only the first and the last part gets blocks 2 and 3 side by side before the last part);
  * split points are only top-level statement starts - never inside an if/for/while body;
  * the best split is found by dynamic programming over the content of the segments (statement keywords,
    called methods, types, operators, first statement, loop/branch structure) compared with the reference
    segments, not only by line counts;
  * comment lines directly above a statement stay with it, unbalanced braces are tolerated.

Checked against hand-annotated exams: Midterm1 (Java) 90% of the files get exactly the grader's split points,
Midterm3 (C++, not used for tuning) 64% (79% of the individual points); most others are off by one statement.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

DEFAULTS = dict(sim_w=1.0, len_w=0.1, lead_w=0.4, first_w=0.2, cov_w=1.0, kind_w=0.0, pre_w=1.0, use_pre=0.0, prop_w=0.08)

KW = {"for", "while", "if", "else", "return", "new", "break", "continue", "do", "switch", "case", "try", "catch",
      "finally", "throw", "null", "true", "false", "int", "boolean", "double", "float", "long", "char", "void",
      "String", "this", "nullptr", "delete", "auto"}
TOK = re.compile(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|[-+*/%<>=!]")
CONTROL = ("for", "while", "if", "return")
CONT = re.compile(r"^\s*(\}|else\b|catch\b|finally\b|\))")


def strip_code(line: str) -> str:
    """Line without string literals and comments (for brace counting and tokens)."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])*'", "''", line)
    line = re.sub(r"//.*", "", line)
    return re.sub(r"/\*.*?\*/", "", line)


def is_comment(line: str) -> bool:
    s = line.strip()
    return s.startswith("//") or (s.startswith("/*") and s.endswith("*/"))


def code_lines(lines: List[str]) -> List[str]:
    return [l for l in lines if l.strip() and not is_comment(l)]


def mask_comments(lines: List[str]) -> List[str]:
    """Lines whose part inside a MULTI-LINE /* ... */ comment is replaced by spaces, so such a comment cannot add
    braces, tokens or statement starts. Lines not touched by a multi-line comment are returned unchanged (single-line
    comments are already handled by strip_code / is_comment). String and char literals are respected."""
    out, in_block = [], False
    for line in lines:
        started_inside = in_block
        buf, i, n = [], 0, len(line)
        while i < n:
            if in_block:
                if line.startswith("*/", i):
                    buf.append("  ")
                    i += 2
                    in_block = False
                else:
                    buf.append(" ")
                    i += 1
            elif line.startswith("/*", i):
                buf.append("  ")
                i += 2
                in_block = True
            elif line.startswith("//", i):
                buf.append(line[i:])
                break
            elif line[i] in "\"'":
                q, j = line[i], i + 1
                while j < n and line[j] != q:
                    j += 2 if line[j] == "\\" else 1
                buf.append(line[i:j + 1])
                i = j + 1
            else:
                buf.append(line[i])
                i += 1
        spans = started_inside or in_block
        out.append("".join(buf) if spans else line)
    return out


_NAME_BEFORE_PAREN = re.compile(r"([A-Za-z_]\w*)\s*\(")
_NOT_DECL = re.compile(r"^\s*(return|new|else|if|while|for|switch|case|throw|do|catch)\b")


def ref_method_name(ref_text: str) -> Optional[str]:
    """Name of the method in the reference (the first code line with '(' before the first assessment block)."""
    m = re.search(r"/\*\*\s*ASSESSMENT\b", ref_text, re.I)
    pre = mask_comments(re.split(r"\r\n|\n|\r", ref_text[: m.start()] if m else ref_text))
    for line in code_lines(pre):
        if re.match(r"^\s*/\*\s*RefCode\w*\s*\*/\s*$", line, re.I):
            continue
        s = strip_code(line)
        if "(" in s:
            mm = _NAME_BEFORE_PAREN.search(s)
            return mm.group(1) if mm else None
    return None


def method_start(lines: List[str], name: Optional[str]) -> int:
    """Index of the line that declares method `name` when it is NOT the first code line (the student wrapped it in a
    class or wrote helper methods above it); 0 otherwise."""
    if not name:
        return 0
    decl = re.compile(r"^\s*(?:[\w<>\[\],*&]+\s+)+[*&]?\s*(?:\w+\s*::\s*)*" + re.escape(name) + r"\s*\(")
    first = next((i for i, l in enumerate(lines) if l.strip() and not is_comment(l)), 0)
    for i, l in enumerate(lines):
        s = strip_code(l)
        if decl.match(s) and not _NOT_DECL.match(s) and not s.rstrip().endswith(";"):
            return 0 if i == first else i
    return 0


def features(lines: List[str]) -> Counter:
    c: Counter = Counter()
    for ln in lines:
        s = strip_code(ln)
        for t in TOK.findall(s):
            if t in KW:
                c[t] += 1
            elif t[0].isdigit():
                if len(t) < 3:
                    c["#" + t] += 1
            elif t[0].isalpha() or t[0] == "_":
                if t[0].islower() and re.search(re.escape(t) + r"\s*\(", s):
                    c["call:" + t.lower()] += 1
                elif t[0].isupper() and not t.isupper():
                    c["type:" + t] += 1
                else:
                    c["ID"] += 1
            else:
                c[t] += 1
    return c


_KIND = re.compile(r"(for|while|do|if|switch|try|return)\b")
_GROUP = {"for": "loop", "while": "loop", "do": "loop"}


def kind(line: str) -> str:
    """Control kind of a statement: loop / if / return / ... , or '' for declarations and plain statements."""
    m = _KIND.match(strip_code(line).strip())
    return _GROUP.get(m.group(1), m.group(1)) if m else ""


def ctrl_set(f: Counter) -> set:
    """Control structures present in a feature counter; for/while/do count as one 'loop'."""
    return {_GROUP.get(k, k) for k in CONTROL if f.get(k)}


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def body_start_of(lines: List[str]) -> int:
    """Index of the first body line: the line after the one that opens the method's brace."""
    for i in range(min(len(lines), 6)):
        if "{" in strip_code(lines[i]):
            return i + 1
    return 1


def method_end(lines: List[str], body_start: int) -> Tuple[List[int], int]:
    """(brace depth at the start of every line, index where the method body ends)."""
    depth, ds, end = 0, [], len(lines)
    for i in range(len(lines)):
        ds.append(depth)
        if i < body_start:
            continue
        s = strip_code(lines[i])
        depth += s.count("{") - s.count("}")
        if depth < 0:
            end = i if s.strip().startswith("}") else i + 1     # '}' alone is excluded, 'return x; }' is code
            break
    return ds, end


def candidates(lines: List[str], body_start: int, ds: List[int], end: int, balanced: bool) -> List[int]:
    """Lines where a segment may start: top-level statements (comment lines stay with the previous segment)."""
    body_indent = None
    P = []
    for i in range(body_start, min(end, len(lines))):
        s = lines[i]
        if not s.strip() or is_comment(s):
            continue
        if body_indent is None:
            body_indent = len(s) - len(s.lstrip())
        prev = strip_code(lines[i - 1]).rstrip() if i > 0 else ""
        starts = i == body_start or prev.endswith((";", "{", "}")) or is_comment(lines[i - 1]) or not prev.strip()
        if CONT.match(s) or not starts:
            continue
        ind = len(s) - len(s.lstrip())
        if ds[i] == 0 or (not balanced and ind <= body_indent):
            P.append(i)
    return P


def ref_preamble(ref_text: str) -> List[str]:
    """Code of the reference between the method signature and its first assessment block (declarations that
    belong to no segment); the student's matching lines stay above the first block."""
    m = re.search(r"/\*\*\s*ASSESSMENT\b", ref_text, re.I)
    pre = [l for l in re.split(r"\r\n|\n|\r", ref_text[: m.start()] if m else ref_text) if l.strip()]
    if pre and re.match(r"^\s*/\*\s*RefCode\w*\s*\*/", pre[0], re.I):
        pre = pre[1:]
    return code_lines(pre[body_start_of(pre):]) if pre else []


def smart_cuts(lines: List[str], ref_segs: List[List[str]], cfg: Optional[dict] = None,
               ref_pre: Optional[List[str]] = None) -> Tuple[List[int], int]:
    """Start line (index into `lines`) of every reference segment; equal values = empty segments in between.
    A start equal to the returned `end` means 'nothing before the end of the method'."""
    c = dict(DEFAULTS)
    c.update({k: v for k, v in (cfg or {}).items() if k in DEFAULTS})
    n = len(ref_segs)
    body_start = body_start_of(lines)
    ds, end = method_end(lines, body_start)
    code = "\n".join(strip_code(l) for l in lines[body_start:end])
    balanced = code.count("{") == code.count("}")
    pts = sorted(set(candidates(lines, body_start, ds, end, balanced)) | {min(body_start, end), end})
    m = len(pts)

    refF = [features(code_lines(s)) for s in ref_segs]
    refL = [len(code_lines(s)) for s in ref_segs]
    refFirst = [features(code_lines(s)[:1]) for s in ref_segs]
    refC = [ctrl_set(f) for f in refF]
    refK = [kind(code_lines(s)[0]) if code_lines(s) else "" for s in ref_segs]

    cache: Dict[Tuple[int, int, int], float] = {}
    # Token counts per line, accumulated per start line: the counter of lines[a:b] is the sum of its line counters
    # (features() is per-line), so every range is built once instead of re-tokenising it for every segment k.
    line_f = [features([l]) if (l.strip() and not is_comment(l)) else None for l in lines]
    stops = set(pts)
    ranges: Dict[Tuple[int, int], Tuple[Counter, int, int]] = {}

    def range_info(a: int, b: int) -> Tuple[Counter, int, int]:
        """(token counter, number of code lines, index of the first code line or -1) of lines[a:b]."""
        hit = ranges.get((a, b))
        if hit is not None:
            return hit
        acc, cnt, first = Counter(), 0, -1
        for i in range(a, len(lines) + 1):
            if i in stops or i == a or i == b or i == len(lines):
                ranges[(a, i)] = (Counter(acc), cnt, first)
            if i == len(lines):
                break
            if line_f[i] is not None:
                acc.update(line_f[i])
                cnt += 1
                if first < 0:
                    first = i
        return ranges.get((a, b)) or ranges[(a, min(max(b, a), len(lines)))]

    # where each segment is expected to start if the student's code were laid out like the reference
    tot_r = max(1, sum(refL))
    span = max(1, min(end, len(lines)) - body_start)
    exp_start, acc = [], 0
    for L in refL:
        exp_start.append(body_start + span * acc / tot_r)
        acc += L

    def seg_cost(k: int, a: int, b: int) -> float:
        key = (k, a, b)
        if key in cache:
            return cache[key]
        fs, nsl, first = range_info(a, b)
        empty = (c["sim_w"] + c["first_w"] + (c["kind_w"] if refK[k] else 0) + c["cov_w"] * (1 if refC[k] else 0)
                 + c["len_w"] * math.log(refL[k] + 1))
        if not nsl:
            v = empty
        else:
            cs = ctrl_set(fs)
            cov = c["cov_w"] * ((1 - len(cs & refC[k]) / len(refC[k])) if refC[k] else 0)
            kc = c["kind_w"] if refK[k] and kind(lines[first]) != refK[k] else 0
            v = (kc + cov + c["sim_w"] * (1 - cosine(fs, refF[k]))
                 + c["first_w"] * (1 - cosine(line_f[first], refFirst[k]))
                 + c["len_w"] * abs(math.log((nsl + 1) / (refL[k] + 1))))
            if refC[k] and not (cs & refC[k]):          # none of the loops / branches / return the reference
                v = max(v, empty)                       # segment has: that is as good as having nothing for it
        v += c["prop_w"] * abs(a - exp_start[k]) / span
        cache[key] = v
        return v

    INF = float("inf")
    dp = [[INF] * m for _ in range(n)]          # dp[k][j]: best cost of segments < k with segment k starting at pts[j]
    bp = [[-1] * m for _ in range(n)]
    pre_f = features(ref_pre or [])
    for j in range(m):
        if ref_pre and c["use_pre"]:     # the reference has declarations before its first block: the student's leading lines should look alike
            lead = code_lines(lines[body_start:pts[j]])
            dp[0][j] = c["pre_w"] * (1 - cosine(features(lead), pre_f)) + c["len_w"] * abs(math.log((len(lead) + 1) / (len(ref_pre) + 1)))
        else:
            dp[0][j] = c["lead_w"] * range_info(body_start, pts[j])[1]
    last_end = min(end, len(lines))
    best, best_j = INF, -1
    for k in range(n):
        for j in range(m):
            if dp[k][j] == INF:
                continue
            a = pts[j]
            if k == n - 1:
                tot = dp[k][j] + seg_cost(k, a, last_end if last_end >= a else a)
                if tot < best:
                    best, best_j = tot, j
                continue
            for jj in range(j, m):
                tot = dp[k][j] + seg_cost(k, a, pts[jj])
                if tot < dp[k + 1][jj]:
                    dp[k + 1][jj], bp[k + 1][jj] = tot, j
    cuts = [0] * n
    j = best_j
    cuts[n - 1] = pts[j]
    for k in range(n - 1, 0, -1):
        j = bp[k][j]
        cuts[k - 1] = pts[j]
    return cuts, end
