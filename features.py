"""
Feature extraction for (student segment, reference segment) pairs.

This is a port of the ORIGINAL training-set generator ("CAGE Feature Generator with Embeddings and
Kernels", script 2.1) and of the dataset preparation (script 2.3), so that the features the ML models
see at prediction time are computed the way they were computed at training time:

  * code (student and reference) is stripped and lower-cased first;
  * AST / CFG / DDG are built with the same line-based rules (no parser involved), written to the same
    text format, and every graph feature is computed from that text;
  * kernels are the GraKeL kernels with the same parameters (VertexHistogram, WL, WL-OA,
    NeighborhoodHash, Propagation, ShortestPath, GraphletSampling, PyramidMatch) and are NOT normalised
    unless the training script normalised them;
  * *_Embedding_Cosine_Distance is (as in training) the cosine SIMILARITY, *_Embedding_Euclidean_Distance the
    euclidean distance between all-MiniLM-L6-v2 sentence embeddings of the graph texts;
  * CFG_GED = size of the symmetric difference of the two CFG edge sets, AST_GED/DDG_GED = line / node edit
    distance (Levenshtein) between the two graph texts;
  * F_<metric> = |student - reference| / reference (0 when the reference value is <= 0), as in script 2.3.

Optional packages (the app still runs without them, but the predictions are then only approximate):
    pip install grakel                 exact kernels (otherwise built-in approximations are used)
    pip install sentence-transformers  exact embeddings (otherwise a hashed bag-of-words stand-in is used)
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter, OrderedDict, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# grakel 0.1.8 still imports numpy.ComplexWarning, which numpy 2.x moved.
try:  # pragma: no cover
    import numpy.exceptions as _npx
    if not hasattr(np, "ComplexWarning"):
        np.ComplexWarning = _npx.ComplexWarning
except Exception:
    pass

import networkx as nx

from proglang import detect_language, language_from_ext  # noqa: E402,F401

# ----------------------------------------------------------------------------- constants (script 2.1)
KEYWORDS = {
    "Java": ["IF", "ELSE", "ELSE_IF", "WHILE", "DO_WHILE", "FOR", "SWITCH", "CASE", "DEFAULT", "TRY", "CATCH", "FINALLY", "CLOSE", "STATEMENT"],
    "C++": ["if", "else", "while", "do", "for", "switch", "case", "default", "try", "catch", "finally", "break", "continue", "return", "goto", "CLOSE", "STATEMENT"],
}
KERNEL_NAMES = ["VertexHistogram", "EdgeHistogram", "WeisfeilerLehman", "WeisfeilerLehmanOA", "NeighborhoodHash",
                "Propagation", "ShortestPath", "GraphletSampling", "PyramidMatch"]


def _pl(lang: str) -> str:
    return "C++" if lang == "cpp" else "Java"


# ----------------------------------------------------------------------------- text graph parsing
def parse_text_graph(text):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if any("Control Flow Graph" in line for line in lines):
        graph_type = "CFG"
    elif any("Data Dependency Graph" in line for line in lines):
        graph_type = "DDG"
    else:
        graph_type = "AST"

    if graph_type == "AST":
        labels, edges, stack = {}, [], []
        label_count = defaultdict(int)
        node_id = 0
        for line in lines:
            indent = len(line) - len(line.lstrip(" "))
            label = line.strip()
            label_count[label] += 1
            labels[node_id] = f"{label}_{label_count[label]}"
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if stack:
                edges.append((stack[-1][1], node_id))
            stack.append((indent, node_id))
            node_id += 1
        return edges, labels

    if graph_type == "CFG":
        labels, edges, prev_id = {}, [], None
        for line in lines:
            m = re.match(r"(\d+)", line)
            if not m:
                continue
            node_id = int(m.group(1))
            labels[node_id] = line
            if prev_id is not None:
                edges.append((prev_id, node_id))
            prev_id = node_id
        return edges, labels

    nodes, edges = {}, []
    for line in lines:
        if line.startswith("Data Dependency Graph"):
            continue
        m_node = re.match(r"(DDG_\d+)\s*\[(\d+)\]", line)
        if m_node:
            nodes[m_node.group(1)] = int(m_node.group(2))
            continue
        m_edge = re.match(r"(DDG_\d+)\s*-->\s*(DDG_\d+)", line)
        if m_edge:
            edges.append((m_edge.group(1), m_edge.group(2)))
    edges_idx = [(nodes[s], nodes[d]) for s, d in edges if s in nodes and d in nodes]
    labels = {idx: lbl for lbl, idx in nodes.items()}
    return edges_idx, labels


# ----------------------------------------------------------------------------- simple metrics
def remove_comments_and_javadoc(code, pl):
    if pl in ("Java", "C++"):
        c = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        return re.sub(r"//.*", "", c)
    return code


def calculate_eloc(code, pl):
    count = 0
    in_multi = in_doc = False
    for line in code.split("\n"):
        line = line.strip()
        if not line:
            continue
        if pl == "Java":
            if line.startswith("/*"):
                in_multi = True
            if line.startswith("/**"):
                in_doc = True
            if line.endswith("*/"):
                in_multi = in_doc = False
                continue
            if in_multi or line.startswith("*") or in_doc or line.startswith("//"):
                continue
        else:
            if line.startswith("/*"):
                in_multi = True
                if line.startswith("/**") or line.startswith("/*!"):
                    in_doc = True
            if line.endswith("*/"):
                in_multi = in_doc = False
                continue
            if in_multi or line.startswith("*") or in_doc or line.startswith("//"):
                continue
        count += 1
        if line.count(";") > 1:
            count += line.count(";") - 1
    return count


_CTRL = {"Java": r"\b(if|else|else if|for|do|while|switch|case|default)\b",
         "C++": r"\b(if|else|while|do|for|switch|case|default)\b"}


def calculate_lloc(code, pl):
    return len(re.findall(_CTRL[pl], remove_comments_and_javadoc(code, pl)))


def calculate_cyclomatic_complexity(code, pl):
    code = remove_comments_and_javadoc(code, pl)
    return 1 + len(re.findall(_CTRL[pl], code)) + len(re.findall(r"(\|\|)|(&&)|(\|)|(&)", code))


def calculate_operands_operators(code, pl):
    code = remove_comments_and_javadoc(code, pl)
    return len(re.findall(r"(\+\+|--|==|!=|<=|>=|\|\||&&|[-+*/%=<>&|!])", code))


# ----------------------------------------------------------------------------- AST
class ASTNode:
    def __init__(self, value, children=None):
        self.value = value
        self.children = children if children else []

    def add_child(self, child):
        self.children.append(child)

    def __repr__(self):
        return self.value


class ASTBuilder:
    def __init__(self, code_lines, pl):
        self.root = None
        self.code_lines = code_lines
        self.pl = pl
        self.remove_comments()
        self.line_types = []
        self.control_keywords = KEYWORDS[self.pl]

    def remove_comments(self):
        cleaned, in_multi = [], False
        for line in self.code_lines:
            stripped = line.strip()
            if "/*" in stripped:
                in_multi = True
                line = re.sub(r"/\*.*?\*/", "", line).strip()
                if "*/" in line:
                    in_multi = False
                else:
                    continue
            if in_multi:
                if "*/" in stripped:
                    in_multi = False
                continue
            line = re.sub(r"//.*", "", line).rstrip()
            if line:
                cleaned.append(line)
        self.code_lines = cleaned

    def determine_line_type(self, line):
        line = line.strip().lower()
        if self.pl == "Java":
            if "if" in line and "else" in line:
                return "ELSE_IF"
            elif "if" in line:
                return "IF"
            elif "else" in line:
                return "ELSE"
            elif "while" in line:
                return "WHILE"
            elif "do " in line:
                return "DO_WHILE"
            elif "for" in line:
                return "FOR"
            elif "switch" in line:
                return "SWITCH"
            elif "case" in line:
                return "CASE"
            elif "default" in line:
                return "DEFAULT"
            elif "try" in line:
                return "TRY"
            elif "catch" in line:
                return "CATCH"
            elif "finally" in line:
                return "FINALLY"
            elif "}" in line:
                return "CLOSE"
            elif "return" in line:
                return "RETURN"
            elif re.match(r"\b[a-zA-Z_$][\w$]*\s*=\s*", line):
                return "ASSIGNMENT"
            elif re.match(r".+;.+", line) and not any(k.lower() in line for k in self.control_keywords):
                return "EXPRESSION"
            return "STATEMENT"
        if self.pl == "C++":
            for key, typ in (("if", "IF"), ("else", "ELSE"), ("while", "WHILE"), ("do", "DO_WHILE"), ("for", "FOR"),
                             ("switch", "SWITCH"), ("case", "CASE"), ("default", "DEFAULT"), ("try", "TRY"),
                             ("catch", "CATCH"), ("finally", "FINALLY"), ("}", "CLOSE"), ("return", "RETURN"),
                             ("break", "BREAK"), ("continue", "CONTINUE"), ("goto", "GOTO")):
                if key in line:
                    return typ
            if re.match(r"\b[a-zA-Z_][\w]*\s*=\s*", line):
                return "ASSIGNMENT"
            if re.match(r".+;.+", line) and not any(k.lower() in line for k in self.control_keywords):
                return "EXPRESSION"
            return "STATEMENT"
        return "UNKNOWN"

    def build_ast(self):
        self.line_types = [(l.strip(), self.determine_line_type(l)) for l in self.code_lines]
        self.root = ASTNode("AST")
        stack = [self.root]
        for _line, t in self.line_types:
            if t in {"WHILE", "DO_WHILE", "IF", "ELSE_IF", "FOR", "SWITCH", "TRY", "CATCH", "FINALLY"}:
                n = ASTNode(t)
                stack[-1].add_child(n)
                stack.append(n)
            elif t == "ELSE":
                n = ASTNode("ELSE")
                if stack and stack[-1].value.startswith("IF"):
                    stack[-1].add_child(n)
                else:
                    stack[-2].add_child(n)       # (IndexError for a lone else at top level, as in training)
                stack.append(n)
            elif t in {"CASE", "DEFAULT"}:
                n = ASTNode("CASE")
                if stack and stack[-1].value.startswith("SWITCH"):
                    stack[-1].add_child(n)
                else:
                    stack[-2].add_child(n)
                stack.append(n)
            elif t == "CLOSE":
                if len(stack) > 1:
                    stack.pop()
            elif t in {"ASSIGNMENT", "EXPRESSION", "RETURN", "BREAK", "CONTINUE", "GOTO"}:
                stack[-1].add_child(ASTNode(t))
            else:
                stack[-1].add_child(ASTNode("STATEMENT"))
        return self.root

    def calculate_depth(self, node=None):
        node = node or self.root
        return 1 if not node.children else 1 + max(self.calculate_depth(c) for c in node.children)

    def calculate_width(self):
        widths: List[int] = []

        def walk(n, d=0):
            if len(widths) <= d:
                widths.append(0)
            widths[d] += 1
            for c in n.children:
                walk(c, d + 1)
        walk(self.root)
        return max(widths)

    def count_nodes(self, node=None):
        node = node or self.root
        return 1 + sum(self.count_nodes(c) for c in node.children)

    def count_edges(self, node=None):
        node = node or self.root
        return sum(len(c.children) for c in node.children) + len(node.children)

    def ast_to_text(self, node=None, indent=0):
        node = node or self.root
        text = " " * indent + str(node) + "\n"
        for c in node.children:
            text += self.ast_to_text(c, indent + 2)
        return text


# ----------------------------------------------------------------------------- CFG
class CFGBuilder:
    def __init__(self, code, pl):
        self.code = code
        self.pl = pl
        self.graph = nx.DiGraph()
        self.node_counter = 0
        self.stack = []
        self.node_labels = {}
        self.current_node = None
        self.build_cfg()

    def build_cfg(self):
        lines = [l.strip() for l in self.code.split("\n") if l.strip()]
        self.current_node = self.new_node("ENTRY")
        self.line_types = [(l, self.determine_line_type(l)) for l in lines]
        self.line_index = 0
        self.process_block(self.current_node)

    def process_block(self, prev_node):
        while self.line_index < len(self.line_types):
            line, t = self.line_types[self.line_index]
            self.line_index += 1
            if t in ("IF", "WHILE", "FOR", "SWITCH", "TRY", "CATCH", "FINALLY"):
                prev_node = self.process_conditional_or_loop(prev_node, t, line)
            elif t == "CLOSE":
                if self.stack:
                    prev_node, _ = self.stack.pop()
            elif line.startswith(("return", "break", "continue", "goto")):
                s = self.new_node("STMT")
                self.graph.add_edge(prev_node, s)
                e = self.new_node("EXIT")
                self.graph.add_edge(s, e)
                return e
            else:
                s = self.new_node("STMT")
                self.graph.add_edge(prev_node, s)
                prev_node = s
        e = self.new_node("EXIT")
        self.graph.add_edge(prev_node, e)
        return e

    def process_conditional_or_loop(self, prev_node, t, line):
        cond = self.new_node(t)
        self.graph.add_edge(prev_node, cond)
        self.stack.append((cond, None))
        end = self.process_block(cond)
        if t == "IF" and self.line_index < len(self.line_types) and self.line_types[self.line_index][1] == "ELSE":
            self.line_index += 1
            els = self.new_node("ELSE")
            self.graph.add_edge(cond, els)
            self.stack[-1] = (end, els)
            end_else = self.process_block(els)
            join = self.new_node("JOIN")
            self.graph.add_edge(end, join)
            self.graph.add_edge(end_else, join)
            end = join
        if t in ("WHILE", "FOR"):
            self.graph.add_edge(end, cond)
        return end

    def new_node(self, label):
        self.node_counter += 1
        self.graph.add_node(self.node_counter)
        self.node_labels[self.node_counter] = label
        return self.node_counter

    def determine_line_type(self, line):
        line = line.strip().lower()
        order = [("if", "else", "ELSE_IF"), ("if", None, "IF"), ("else", None, "ELSE"), ("while", None, "WHILE"),
                 ("do", None, "DO_WHILE"), ("for", None, "FOR"), ("switch", None, "SWITCH"), ("case", None, "CASE"),
                 ("default", None, "DEFAULT"), ("try", None, "TRY"), ("catch", None, "CATCH"),
                 ("finally", None, "FINALLY"), ("}", None, "CLOSE"), ("return", None, "RETURN")]
        if self.pl == "C++":
            order += [("break", None, "BREAK"), ("continue", None, "CONTINUE"), ("goto", None, "GOTO")]
        elif self.pl != "Java":
            return "UNKNOWN"
        for a, b, typ in order:
            if a in line and (b is None or b in line):
                return typ
        return "STATEMENT"

    def calculate_width(self):
        if not self.graph.nodes:
            return 0
        visited, queue, wbl, mx = set(), [(self.current_node, 0)], {}, 0
        while queue:
            node, depth = queue.pop(0)
            wbl[depth] = wbl.get(depth, 0) + 1
            mx = max(mx, wbl[depth])
            for nb in self.graph.successors(node):
                if nb not in visited:
                    visited.add(nb)
                    queue.append((nb, depth + 1))
        return mx

    def calculate_depth(self):
        if not self.graph.nodes:
            return 0
        best, stack, steps = 0, [(1, 1, {1})], 0
        while stack and steps < 200000:       # (training used an unbounded DFS; the cap only guards pathological loops)
            steps += 1
            cur, d, path = stack.pop()
            best = max(best, d)
            for nb in self.graph.successors(cur):
                if nb not in path:
                    stack.append((nb, d + 1, path | {nb}))
        return best

    def count_nodes(self):
        return self.graph.number_of_nodes()

    def count_edges(self):
        return self.graph.number_of_edges()

    def cfg_to_text(self):
        kw = {"if", "while", "for", "switch", "return", "break", "continue", "goto", "else", "exit", "stmt",
              "entry", "join", "try", "catch", "finally", "do"}

        def fmt(label):
            parts = label.strip().split()
            return "_".join(p.upper() if p.lower() in kw else p.lower() for p in parts)

        text = "Control Flow Graph:\n"
        for node in sorted(self.graph.nodes):
            text += f"{node}_{fmt(self.node_labels.get(node, str(node)))}\n"
            for succ in self.graph.successors(node):
                text += f"  -> {succ}_{fmt(self.node_labels.get(succ, str(succ)))}\n"
        return text


# ----------------------------------------------------------------------------- DDG
_JAVA_KW = {'int', 'float', 'double', 'char', 'boolean', 'byte', 'short', 'long', 'void', 'class', 'public', 'private',
            'protected', 'static', 'final', 'if', 'else', 'while', 'for', 'do', 'switch', 'case', 'break', 'continue',
            'return', 'new', 'this', 'super', 'true', 'false', 'null', 'System', 'out', 'println', 'print'}
_CPP_KW_SMALL = {'int', 'float', 'double', 'char', 'bool', 'short', 'long', 'double', 'long double', 'void', 'class',
                 'public', 'private', 'protected', 'static', 'const', 'virtual', 'friend', 'inline', 'explicit',
                 'mutable', 'if', 'else', 'while', 'for', 'do', 'switch', 'case', 'break', 'continue', 'goto', 'return',
                 'new', 'delete', 'this', 'super', 'true', 'false', 'nullptr', 'std', 'cout', 'cin', 'endl'}
_CPP_KW_BIG = {
    'alignas', 'alignof', 'and', 'and_eq', 'asm', 'atomic_cancel', 'atomic_commit', 'atomic_noexcept', 'auto',
    'bitand', 'bitor', 'bool', 'break', 'case', 'catch', 'char', 'char8_t', 'char16_t', 'char32_t', 'class', 'compl',
    'concept', 'const', 'consteval', 'constexpr', 'constinit', 'const_cast', 'continue', 'co_await', 'co_cancel',
    'co_for', 'co_induce', 'co_return', 'co_spawn', 'co_yield', 'decltype', 'default', 'delete', 'do', 'double',
    'dynamic_cast', 'else', 'enum', 'explicit', 'export', 'extern', 'false', 'float', 'for', 'friend', 'goto', 'if',
    'inline', 'int', 'long', 'mutable', 'namespace', 'new', 'noexcept', 'not', 'not_eq', 'nullptr', 'operator', 'or',
    'or_eq', 'private', 'protected', 'public', 'reflexpr', 'register', 'reinterpret_cast', 'requires', 'return',
    'short', 'signed', 'sizeof', 'static', 'static_assert', 'static_cast', 'struct', 'switch', 'synchronized',
    'template', 'this', 'thread_local', 'throw', 'true', 'try', 'typedef', 'typeid', 'typename', 'union', 'unsigned',
    'using', 'virtual', 'void', 'volatile', 'wchar_t', 'while', 'xor', 'xor_eq', 'std', 'cout', 'cin', 'endl'}


class DDGBuilder:
    def __init__(self, code, pl, external_vars=None):
        self.code = code
        self.pl = pl
        self.graph = {}
        self.variables = {}
        self.external_vars = external_vars if external_vars else set()
        self.node_counter = 0
        self.build_ddg()

    def build_ddg(self):
        lines = [l.strip() for l in self.code.split("\n") if l.strip()]
        java = self.pl == "Java"
        ext = self.extract_java_variables if java else self.extract_cpp_variables
        types = (['int', 'float', 'double', 'char', 'boolean', 'byte', 'short', 'long'] if java
                 else ['int', 'float', 'double', 'char', 'bool', 'short', 'long', 'double', 'long double'])
        for line_num, line in enumerate(lines):
            def_vars, use_vars = set(), set()
            s = line.strip()
            m = re.match(r'(public|private|protected)?\s*(static\s+)?[\w<>\[\]]+\s+\w+\s*\(([^)]*)\)', s)
            if m:
                for param in [p.strip() for p in m.group(3).split(',') if p.strip()]:
                    if ' ' in param:
                        def_vars.add(param.split()[-1])
            elif s.startswith(('for', 'while', 'do')):
                if s.startswith('for'):
                    parts = [p.strip() for p in s[s.find('(') + 1:s.rfind(')')].split(';')]
                    if len(parts) >= 1 and any(kw in parts[0] for kw in types):
                        decl = parts[0].split('=')
                        if len(decl) > 1:
                            name = decl[0].split()[-1]
                            def_vars.add(name.strip() if java else name.replace('*', '').replace('&', '').strip())
                    if len(parts) >= 2:
                        use_vars.update(ext(parts[1]))
                    if len(parts) >= 3:
                        use_vars.update(ext(parts[2]))
                elif s.startswith('while') or ('while' in s and line_num > 0 and 'do' in lines[line_num - 1]):
                    use_vars.update(ext(s[s.find('(') + 1:s.rfind(')')]))
            elif any((kw + ' ') in s for kw in (types + ([] if java else ['long double']))) and '=' in s:
                parts = s.split('=')
                lhs, rhs = parts[0].strip(), '='.join(parts[1:]).strip()
                name = lhs.split()[-1].replace(';', '')
                if not java:
                    name = name.replace('*', '').replace('&', '')
                def_vars.add(name.strip())
                use_vars.update(ext(rhs))
            elif '=' in s and not s.startswith(('if', 'switch', 'case', 'return', 'break', 'continue') + (() if java else ('goto',))):
                parts = s.split('=')
                def_vars.update(ext(parts[0].strip()))
                use_vars.update(ext('='.join(parts[1:]).strip()))
            else:
                use_vars.update(ext(s))
            kw = _JAVA_KW if java else _CPP_KW_SMALL
            use_vars = {v for v in use_vars if v not in kw}
            def_vars = {v for v in def_vars if v not in kw}

            node_id = self.new_node(f"Line {line_num + 1}")
            self.graph[node_id] = {'line_num': line_num, 'dependencies': []}
            for var in use_vars:
                if var in self.variables:
                    for def_node in self.variables[var]:
                        self.graph[def_node]['dependencies'].append((node_id, var, "Data"))
                elif var in self.external_vars:
                    self.graph[node_id]['dependencies'].append(("EXT_" + var, var, "Data"))
            for var in def_vars:
                self.variables.setdefault(var, []).append(node_id)
            if s.startswith(('if', 'while', 'for', 'switch', 'try', 'catch', 'finally')):
                nxt = self.get_node_for_line(line_num + 1)
                if nxt:
                    self.graph[node_id]['dependencies'].append((nxt, None, "Control"))

    def extract_java_variables(self, expression):
        v = set()
        ns = re.sub(r"'[^']*'", '', re.sub(r'"[^"]*"', '', expression))
        nm = re.sub(r'\.\w+\([^)]*\)', '', ns)
        v.update(re.findall(r'(?<![\.\w])([a-zA-Z_]\w*)\b(?![\(\w])', nm))
        v.update(re.findall(r'\b([a-zA-Z_]\w*)\s*\[', nm))
        q = re.findall(r'(?:^|\.)([a-zA-Z_]\w*)', nm)
        v.update(x for x in q if not x[0].isupper() and x not in {'this', 'super', 'class', 'new'})
        return v

    def extract_cpp_variables(self, expression):
        v = set()
        ns = re.sub(r"'[^']*'", '', re.sub(r'"[^"]*"', '', expression))
        nm = re.sub(r'\b\w+\s*\(.*?\)', '', ns)
        v.update(re.findall(r'(?<![>\w])([a-zA-Z_]\w*)\b(?![\w\(])', nm))
        v.update(re.findall(r'\b([a-zA-Z_]\w*)\s*\[', ns))
        return {x for x in v if x not in _CPP_KW_BIG}

    def new_node(self, label):
        self.node_counter += 1
        return f"DDG_{self.node_counter} [{label}]"

    def get_node_for_line(self, line_num):
        for node_id, data in self.graph.items():
            if data['line_num'] == line_num:
                return node_id
        return None

    def ddg_to_text(self):
        text = "Data Dependency Graph:\n\nNodes:\n"
        for node_id, data in self.graph.items():
            label = node_id.split('[')[0].strip()
            if label.startswith("DDG_"):
                text += f"  {label} [{data['line_num'] + 1}]\n"
        printed = set()
        for _nid, data in self.graph.items():
            for dep in data['dependencies']:
                if dep[0].startswith("EXT_") and dep[0] not in printed:
                    text += f"  {dep[0]} // External definition\n"
                    printed.add(dep[0])
        for var in self.external_vars:
            lab = f"EXT_{var}"
            if lab not in printed:
                text += f"  {lab} // External definition\n"
                printed.add(lab)
        text += "\nDependencies:\n"
        for node_id, data in self.graph.items():
            for target, var, typ in data['dependencies']:
                src = node_id.split('[')[0].strip()
                tgt = target.split('[')[0].strip() if '[' in target else target
                text += f"  {src} --> {tgt} [{typ}: {var}]\n"
        return text

    def calculate_depth(self):
        if not self.graph:
            return 0
        dg, ids = nx.DiGraph(), {}
        for node_id, data in self.graph.items():
            s = node_id.split('[')[0].strip()
            ids.setdefault(s, len(ids))
            for dep in data['dependencies']:
                t = dep[0].split('[')[0].strip()
                ids.setdefault(t, len(ids))
                dg.add_edge(ids[s], ids[t])
        if not dg.nodes:
            return 0
        best = 0
        sources = [n for n, d in dg.in_degree() if d == 0] or [next(iter(dg.nodes))]
        for src in sources:
            stack, steps = [(src, 1, {src})], 0
            while stack and steps < 200000:
                steps += 1
                u, d, path = stack.pop()
                best = max(best, d)
                for v in dg.successors(u):
                    if v not in path:
                        stack.append((v, d + 1, path | {v}))
        return best

    def calculate_width(self):
        return self.count_nodes()

    def count_nodes(self):
        nodes = set()
        for line in self.ddg_to_text().splitlines():
            if line.startswith("  DDG_"):
                nodes.add(line.split("[")[0].strip())
            elif line.startswith("  EXT_"):
                nodes.add(line.split("//")[0].strip())
        return len(nodes)

    def count_edges(self):
        return sum(1 for l in self.ddg_to_text().splitlines() if l.startswith("  ") and "-->" in l)

    def count_variables(self):
        return len(self.variables)


# ----------------------------------------------------------------------------- GED (script 2.1 definitions)
def _levenshtein(a, b):
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = prev[j - 1] if ai == b[j - 1] else 1 + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[m]


def calculate_ast_ged(t1: str, t2: str) -> int:
    f = lambda t: [l.strip().split(":")[0] if ":" in l else l.strip() for l in t.strip().split("\n") if l.strip()]
    return _levenshtein(f(t1), f(t2))


def parse_cfg(text):
    nodes, edges, cur = set(), set(), None
    for line in text.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("->"):
            if cur is None:
                continue
            m = re.match(r"->\s*(\d+)_([a-zA-Z_]+)", s)
            if m:
                tgt = m.group(0)[3:].strip()
                edges.add((cur, tgt))
                nodes.add(tgt)
        else:
            if re.match(r"(\d+)_([a-zA-Z_]+)", s):
                cur = s
                nodes.add(cur)
    return nodes, edges


def calculate_cfg_ged(t1: str, t2: str) -> int:
    return len(parse_cfg(t1)[1].symmetric_difference(parse_cfg(t2)[1]))


def calculate_ddg_ged(t1: str, t2: str) -> int:
    def nodes(text):
        out, rec = [], False
        for line in text.strip().split("\n"):
            if line.startswith("Dependencies:"):
                rec = True
                continue
            if rec and "-->" in line:
                p = line.split("-->")
                out.append(p[0].strip())
                out.append(p[1].strip().split()[0])
        return list(set(out))      # (training used list(set(...)): order is arbitrary there too)
    return _levenshtein(nodes(t1), nodes(t2))


# ----------------------------------------------------------------------------- GraKeL kernels
# GraKeL's own kernel code (vendored, pure Python - see grakel_lite/__init__.py) with the parameters used for training.
import warnings as _w
from grakel_lite import (Graph as _GkGraph, NeighborhoodHash as _NH, Propagation as _PR, ShortestPath as _SP,
                         GraphletSampling as _GS, PyramidMatch as _PM, VertexHistogram as _VH,
                         WeisfeilerLehman as _WL, WeisfeilerLehmanOptimalAssignment as _WLOA)

# NeighborhoodHash, Propagation and GraphletSampling are randomised.  The training script passed no random state
# (its sampling={'seed': 42} is ignored by GraKeL), so its features carry that noise; here the generator is seeded so
# that the same code always gets the same grade.
KERNEL_SEED = 42

_GK_FACTORY = {
    "VertexHistogram": lambda: _VH(),
    "WeisfeilerLehman": lambda: _WL(n_iter=3, base_graph_kernel=_VH),   # the class, as in training (an instance is rejected)
    "WeisfeilerLehmanOA": lambda: _WLOA(n_iter=3),
    "NeighborhoodHash": lambda: _NH(random_state=KERNEL_SEED),
    "Propagation": lambda: _PR(random_state=KERNEL_SEED),
    "ShortestPath": lambda: _SP(normalize=True),
    "GraphletSampling": lambda: _GS(normalize=True, sampling={'n_samples': 100}, random_state=KERNEL_SEED),
    "PyramidMatch": lambda: _PM(normalize=True),
}


def prepare_graph_for_grakel(edges, labels):
    if not labels:
        labels, edges = {0: "empty"}, []
    ids = sorted(labels.keys())
    nmap = {o: i for i, o in enumerate(ids)}
    int_edges = [(nmap[a], nmap[b]) for a, b in edges if a in nmap and b in nmap]
    int_labels = {nmap[o]: str(l) for o, l in labels.items()}
    if not int_edges:
        int_edges = [(i, i) for i in range(len(int_labels))]
    return int_edges, int_labels


def kernel_value(name: str, sg, rg) -> float:
    """K[student, reference] of one kernel for two parsed (edges, labels) graphs; -1 when it cannot be computed
    (the training script stored -1 for kernels that failed, and for EdgeHistogram, which needs edge labels)."""
    try:
        if name not in _GK_FACTORY:
            return -1.0
        se, sl = prepare_graph_for_grakel(*sg)
        re_, rl = prepare_graph_for_grakel(*rg)
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            X = [_GkGraph(se, node_labels=sl), _GkGraph(re_, node_labels=rl)]
            return float(np.nan_to_num(_GK_FACTORY[name]().fit_transform(X)[0, 1]))
    except Exception:  # noqa: BLE001
        return -1.0


# ----------------------------------------------------------------------------- embeddings
_ST_MODEL = None
_ST_TRIED = False
_ST_KIND = "approximate"
_ST_LOCK = threading.Lock()
EMBED_DIM = 384


class _LRU:
    """Thread-safe bounded cache that evicts the least recently used entry (instead of clearing everything)."""

    def __init__(self, size: int):
        self.size, self._d, self._lock = size, OrderedDict(), threading.Lock()

    def get(self, key):
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)


_EMB_CACHE = _LRU(8000)


def have_minilm() -> bool:
    return _minilm() is not None


def embedding_backend() -> str:
    """'sentence-transformers', 'fastembed' (same all-MiniLM-L6-v2 weights through ONNX) or 'approximate'."""
    _minilm()
    return _ST_KIND


def _minilm():
    global _ST_MODEL, _ST_TRIED, _ST_KIND
    if _ST_TRIED:
        return _ST_MODEL
    with _ST_LOCK:
        if not _ST_TRIED:
            try:
                from sentence_transformers import SentenceTransformer
                _ST_MODEL, _ST_KIND = SentenceTransformer("all-MiniLM-L6-v2"), "sentence-transformers"
            except Exception:  # noqa: BLE001
                try:
                    from fastembed import TextEmbedding
                    m = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
                    try:                                   # sentence-transformers truncates this model at 256 tokens
                        m.model.tokenizer.enable_truncation(max_length=256)
                    except Exception:  # noqa: BLE001
                        pass
                    _ST_MODEL, _ST_KIND = m, "fastembed"
                except Exception:  # noqa: BLE001
                    _ST_MODEL, _ST_KIND = None, "approximate"
            _ST_TRIED = True
    return _ST_MODEL


def _hash_embed(text: str) -> np.ndarray:
    """Stand-in used only when sentence-transformers is not installed: unit-norm hashed bag of tokens."""
    v = np.zeros(EMBED_DIM)
    for tok, c in Counter(re.findall(r"[A-Za-z_]+|\d+|->|-->", text)).items():
        h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
        v[h % EMBED_DIM] += (1 if (h >> 9) & 1 else -1) * (1 + math.log(c))
    n = np.linalg.norm(v)
    return v / n if n else v


def embed_text(text: str) -> List[float]:
    if not text:
        return []
    key = hashlib.md5(text.encode("utf-8", "replace")).hexdigest()
    hit = _EMB_CACHE.get(key)
    if hit is None:
        m = _minilm()
        if m is not None:
            with _ST_LOCK:
                if _ST_KIND == "fastembed":
                    v = np.asarray(next(iter(m.embed([text]))), dtype=float)
                    n = np.linalg.norm(v)
                    hit = v / n if n else v
                else:
                    hit = np.asarray(m.encode(text), dtype=float)
        else:
            hit = _hash_embed(text)
        _EMB_CACHE.put(key, hit)
    return hit.tolist()


def cosine_value(e1, e2) -> float:
    if not len(e1) or not len(e2):
        return -1.0
    a, b = np.asarray(e1, float), np.asarray(e2, float)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def euclid_value(e1, e2) -> float:
    if not len(e1) or not len(e2):
        return -1.0
    return float(np.linalg.norm(np.asarray(e1, float) - np.asarray(e2, float)))


# ----------------------------------------------------------------------------- one code fragment
class Side:
    """Everything derived from one code fragment (done once per fragment; references are cached)."""

    def __init__(self, code: str, lang: str):
        self.pl = _pl(lang)
        self.code = code.strip().lower()
        self.basic = {"ELOC": calculate_eloc(self.code, self.pl), "CC": calculate_cyclomatic_complexity(self.code, self.pl),
                      "LLOC": calculate_lloc(self.code, self.pl),
                      "Operands_Operators": calculate_operands_operators(self.code, self.pl)}
        self.text: Dict[str, str] = {}
        self.metrics: Dict[str, float] = dict(self.basic)
        self.failed: set = set()
        self._parsed: Dict[str, tuple] = {}
        self._emb: Dict[str, List[float]] = {}
        try:
            b = ASTBuilder(self.code.splitlines(), self.pl)
            b.build_ast()
            self.text["AST"] = b.ast_to_text()
            self.metrics.update({"AST_Tree_Depth": b.calculate_depth(), "AST_Tree_Width": b.calculate_width(),
                                 "AST_Node_Count": b.count_nodes(), "AST_Edge_Count": b.count_edges()})
        except Exception:  # noqa: BLE001
            self.failed.add("AST")
        try:
            c = CFGBuilder(self.code, self.pl)
            self.text["CFG"] = c.cfg_to_text()
            self.metrics.update({"CFG_Tree_Depth": c.calculate_depth(), "CFG_Tree_Width": c.calculate_width(),
                                 "CFG_Node_Count": c.count_nodes(), "CFG_Edge_Count": c.count_edges()})
        except Exception:  # noqa: BLE001
            self.failed.add("CFG")
        try:
            d = DDGBuilder(self.code, self.pl)
            self.text["DDG"] = d.ddg_to_text()
            self.metrics.update({"DDG_Tree_Depth": d.calculate_depth(), "DDG_Tree_Width": d.calculate_width(),
                                 "DDG_Node_Count": d.count_nodes(), "DDG_Edge_Count": d.count_edges(),
                                 "DDG_Var_Count": d.count_variables()})
        except Exception:  # noqa: BLE001
            self.failed.add("DDG")

    def parsed(self, g):
        if g not in self._parsed:
            self._parsed[g] = parse_text_graph(self.text[g])
        return self._parsed[g]

    def emb(self, g):
        if g not in self._emb:
            self._emb[g] = embed_text(self.text[g])
        return self._emb[g]


_SIDE_CACHE = _LRU(2000)


def side_for(code: str, lang: str) -> Side:
    key = (lang, hashlib.md5(code.encode("utf-8", "replace")).hexdigest())
    s = _SIDE_CACHE.get(key)
    if s is None:
        s = Side(code, lang)
        _SIDE_CACHE.put(key, s)
    return s


def relative_error(student: float, ref: float) -> float:
    """Script 2.3: F_X = |X - Ref_X| / Ref_X, and 0 when Ref_X <= 0 or the result is not finite."""
    try:
        if ref is None or ref <= 0:
            return 0.0
        v = abs(student - ref) / ref
        return float(v) if math.isfinite(v) else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def compute_feature(name: str, S: Side, R: Side) -> float:
    if name.startswith("F_"):
        base = name[2:]
        a = -1 if base not in S.metrics else S.metrics[base]
        b = R.metrics.get(base, -1)
        return relative_error(a, b)
    if name in S.basic or name in S.metrics:
        return float(S.metrics.get(name, -1))
    g, _, rest = name.partition("_")
    if g not in ("AST", "CFG", "DDG"):
        raise KeyError(name)
    if g in S.failed or g in R.failed:
        return -1.0                      # the training script stored -1 for a graph that could not be built
    if rest == "GED":
        fn = {"AST": calculate_ast_ged, "CFG": calculate_cfg_ged, "DDG": calculate_ddg_ged}[g]
        return float(fn(R.text[g], S.text[g]))
    if rest == "Embedding_Cosine_Distance":
        return cosine_value(R.emb(g), S.emb(g))
    if rest == "Embedding_Euclidean_Distance":
        return euclid_value(R.emb(g), S.emb(g))
    if rest.endswith("_Similarity"):
        return kernel_value(rest[: -len("_Similarity")], S.parsed(g), R.parsed(g))
    if rest in ("Tree_Depth", "Tree_Width", "Node_Count", "Edge_Count", "Var_Count"):
        return float(S.metrics.get(name, -1))
    raise KeyError(name)


def extract_features(student_code: str, ref_code: str, feature_names: Iterable[str],
                     language: str = "auto", cfg: Optional[dict] = None) -> Tuple[Dict[str, float], List[str]]:
    """Return ({feature: value}, [notes]).  Features that cannot be computed get 0.0 and a note."""
    cfg = cfg or {}
    lang = detect_language(ref_code, language)
    notes: List[str] = []
    S, R = side_for(student_code, lang), side_for(ref_code, lang)
    out: Dict[str, float] = {}
    for name in feature_names:
        try:
            out[name] = compute_feature(name, S, R)
        except Exception as e:  # noqa: BLE001
            out[name] = 0.0
            notes.append(f"{name}: {type(e).__name__}: {str(e)[:60]}")
    return out, notes
