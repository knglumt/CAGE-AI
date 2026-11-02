"""End-to-end assessment pipeline for one exam folder."""
from __future__ import annotations

import csv
import json
import os
import re
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import prompts
import results as _res
import segments as _seg
import splitter as _split
from llm_client import LLMClient, LLMError, LLMFatal, parse_score
from ml_scorer import MLScorer
from proglang import detect_language
from segments import (atomic_write, read_text, Segment, clean_code, reset_markers, set_grade, choose_ref_key, get_ref_tag, parse_segments, squash, strip_fences,
                      strip_markers, student_id_from_file)

STUDENT_RE = re.compile(r"^S\d+.*\.(txt|java|cpp|cc|h)$", re.I)
SKIP_DIRS = {"assessment", "mlmodels", "results"}


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def fmt(v):
    if v is None or v == "":
        return ""
    return str(int(v)) if float(v).is_integer() else str(v)


@dataclass
class RefFile:
    name: str            # stem, e.g. RefCode2
    path: str
    text: str
    preamble: str
    segments: List[Segment]
    lang: str = "java"


@dataclass
class Question:
    name: str
    path: str
    refs: Dict[str, RefFile]       # lower-case stem -> RefFile
    default_ref: str               # lower-case stem
    students: Dict[str, str]       # student id -> file path


class Stopped(Exception):
    pass


class Pipeline:
    def __init__(self, cfg: dict, base_dir: str, log: Callable[[str], None] = print,
                 progress: Optional[Callable[[int, int], None]] = None,
                 stop: Optional[threading.Event] = None):
        self.cfg, self.base_dir, self.log = cfg, base_dir, log
        _seg.DEFAULT_REF = cfg.get("default_ref", "RefCode") or "RefCode"
        self._llm_obj: Optional[LLMClient] = None
        self._ml_errors = 0
        self.progress = progress or (lambda a, b: None)
        self.stop = stop or threading.Event()
        self.ml: Optional[MLScorer] = None
        self.model_overrides: dict = {}
        self.rows: List[dict] = []
        self.feat_rows: List[dict] = []
        self.errors: List[str] = []
        self._lock = threading.Lock()

    @property
    def llm(self) -> LLMClient:
        """Created on first use, so ML-only runs with existing annotations need no LLM settings."""
        with self._lock:
            if self._llm_obj is None:
                self._llm_obj = LLMClient(self.cfg)
            return self._llm_obj

    # ------------------------------------------------------------------ discovery
    def discover(self, exam_dir: str) -> List[Question]:
        qs = []
        for d in sorted(os.listdir(exam_dir), key=natural_key):
            p = os.path.join(exam_dir, d)
            if not os.path.isdir(p) or d.lower() in SKIP_DIRS or d.startswith((".", "_")):
                continue
            refs, students = {}, {}
            for f in sorted(os.listdir(p)):
                fp = os.path.join(p, f)
                if not os.path.isfile(fp):
                    continue
                stem = os.path.splitext(f)[0]
                if stem.lower().startswith("refcode"):
                    text = read_text(fp)
                    pre, segs = parse_segments(text)
                    lang = detect_language(text, self.cfg.get("language", "auto"), fp)
                    refs[stem.lower()] = RefFile(stem, fp, text, pre, segs, lang)
                elif STUDENT_RE.match(f):
                    students[student_id_from_file(f)] = fp
            if not refs:
                self.log(f"[skip] {d}: no RefCode file")
                continue
            default = choose_ref_key(refs, None)
            qs.append(Question(d, p, refs, default, students))
        qs.sort(key=lambda q: (not re.fullmatch(r"q\d+", q.name, re.I), natural_key(q.name)))
        return qs

    def pick_ref(self, q: Question, student_text: str) -> RefFile:
        tag = get_ref_tag(student_text)
        if tag:
            if tag.lower() in q.refs:
                return q.refs[tag.lower()]
            self.log(f"  warning: tag {tag} has no file in {q.name}; using default RefCode")
        return q.refs[q.default_ref]

    # ------------------------------------------------------------------ step 1: annotate
    def annotate(self, ref: RefFile, student_text: str) -> str:
        n = len(ref.segments)
        pts = ", ".join(f"{s.index}: {s.grade}" for s in ref.segments)
        user = prompts.ANNOTATE_USER.format(n=n, points_list=pts, ref_code=ref.text, student_code=student_text)
        last = ""
        for attempt in range(int(self.cfg.get("annotation_attempts", 3))):
            out = strip_fences(self.llm.chat(prompts.ANNOTATE_SYSTEM, user))
            _, segs = parse_segments(out)
            if len(segs) != n:
                last = f"expected {n} markers, got {len(segs)}"
            elif squash(strip_markers(out)) != squash(strip_markers(student_text)):
                last = "LLM changed the student code"
            else:
                return out
            self.log(f"    annotation attempt {attempt + 1} rejected: {last}")
        raise LLMError(f"annotation failed ({last})")

    def _segment(self, q: Question, sid: str, ref: RefFile, text: str) -> str:
        """Annotate student text with /** ASSESSMENT */ blocks using the selected segmentation mode."""
        annotated = None
        mode = str(self.cfg.get("segmentation", "rules")).lower()
        if annotated is None and mode in ("rules", "rules_llm"):
            try:                                      # QuestionSplitter logic: no LLM needed
                annotated = _split.annotate(text, ref.text, self.cfg)
                self.log(f"  {q.name}/{sid}: segmented by code splitting")
            except _split.SplitError as e:
                if mode == "rules":
                    raise RuntimeError(f"code splitting failed: {e} (choose 'Code splitting (LLM Supported)' to use the LLM when it fails)")
                self.log(f"  {q.name}/{sid}: code splitting failed ({e}) - using the LLM")
        if annotated is None:
            try:
                annotated = self.annotate(ref, text)
            except LLMError as e:
                if mode != "llm_rules":
                    raise
                self.log(f"  {q.name}/{sid}: LLM splitting failed ({str(e)[:80]}) - using code splitting")
                try:
                    annotated = _split.annotate(text, ref.text, self.cfg)
                except _split.SplitError as e2:
                    raise RuntimeError(f"LLM splitting and code splitting both failed ({e2})")
        return annotated

    def segment_originals(self, exam_dir: str) -> dict:
        """Apply the selected segmentation to the ORIGINAL student files, updating them in place (a .bak copy of each
        original is kept in the backup/ subfolder the first time). Existing blocks, grades and feedback in the file are replaced."""
        questions = self.discover(exam_dir)
        if not questions:
            raise RuntimeError("No question folders with RefCode files found in the selected folder.")
        jobs = [(q, sid, p) for q in questions for sid, p in sorted(q.students.items())]
        res = {"done": 0, "failed": 0, "total": len(jobs)}
        self.progress(0, len(jobs))
        self.log(f"Student Code Segmentation: {len(jobs)} student files, mode = {self.cfg.get('segmentation', 'rules')}")

        def work(job):
            q, sid, p = job
            if self.stop.is_set():
                return
            try:
                raw = read_text(p)
                text = strip_markers(raw)
                ref = self.pick_ref(q, text)
                annotated = self._segment(q, sid, ref, text)
                if len(parse_segments(annotated)[1]) != len(ref.segments):
                    raise RuntimeError("segment count differs from the reference")
                bak_dir = os.path.join(os.path.dirname(p), "backup")
                bak = os.path.join(bak_dir, os.path.basename(p) + ".bak")
                if not os.path.exists(bak):
                    os.makedirs(bak_dir, exist_ok=True)
                    atomic_write(bak, raw)
                atomic_write(p, annotated)
                with self._lock:
                    res["done"] += 1
            except Exception as e:  # noqa: BLE001
                with self._lock:
                    res["failed"] += 1
                self.log(f"  {q.name}/{sid}: NOT segmented - {type(e).__name__}: {str(e)[:120]}")
            with self._lock:
                self.progress(res["done"] + res["failed"], len(jobs))

        workers = max(1, int(self.cfg.get("llm_workers", 2))) if str(self.cfg.get("segmentation", "rules")).lower() != "rules" else 1
        if workers == 1:
            for j in jobs:
                work(j)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(work, jobs))
        self.log(f"Student Code Segmentation finished: {res['done']} files updated, {res['failed']} failed "
                 f"(originals kept as backup/<file>.bak).")
        return res

    # ------------------------------------------------------------------ per student/question
    def process_student(self, exam: str, q: Question, sid: str, path: str, do_ml: bool, do_llm: bool, force: bool,
                        use_existing: bool = False):
        if self.stop.is_set():
            raise Stopped()
        raw = read_text(path)
        # scores / feedback / warnings already written in the original student file are discarded:
        # neither the annotation prompt nor the estimators ever see them
        text = strip_markers(raw)
        ref = self.pick_ref(q, text)
        lang = detect_language(ref.text + "\n" + text, self.cfg.get("language", "auto"), ref.path)
        adir = os.path.join(q.path, "Assessment")
        os.makedirs(adir, exist_ok=True)
        ann_path = os.path.join(adir, f"{sid}.txt")

        # 1) annotated file (cached)
        annotated = None
        cached = False
        if os.path.exists(ann_path) and not force:
            cand = read_text(ann_path)
            if len(parse_segments(cand)[1]) == len(ref.segments) and squash(strip_markers(cand)) == squash(strip_markers(text)):
                annotated = cand
                cached = True
        if annotated is None and use_existing:
            n = len(parse_segments(raw)[1])
            if n == len(ref.segments):
                annotated = reset_markers(raw)        # keep the segment definitions, drop their old scores
                atomic_write(ann_path, annotated)
                self.log(f"  {q.name}/{sid}: existing segment annotations used")
            elif n > 0:
                self.log(f"  {q.name}/{sid}: {n} existing blocks but {ref.name} has {len(ref.segments)} segments - using the LLM")
        if annotated is None:
            annotated = self._segment(q, sid, ref, text)
        if not cached:
            atomic_write(ann_path, annotated)
        _, ssegs = parse_segments(annotated)
        for ss in ssegs:
            ss.code = clean_code(ss.code)
        apply = (self.cfg.get("apply_grades") or "none").lower()
        new_grades = {}

        # 2) split into segment folders
        for rs, ss in zip(ref.segments, ssegs):
            sdir = os.path.join(adir, f"segment_{rs.index}")
            os.makedirs(sdir, exist_ok=True)
            with open(os.path.join(sdir, f"{sid}.txt"), "w", encoding="utf-8") as fh:
                fh.write(ss.code + "\n")
            with open(os.path.join(sdir, f"{ref.name}.txt"), "w", encoding="utf-8") as fh:
                fh.write(rs.code + "\n")

        # 3-5) estimates
        for rs, ss in zip(ref.segments, ssegs):
            if self.stop.is_set():
                raise Stopped()
            row = {"Exam_Name": exam, "Student_ID": sid, "Question_ID": q.name, "Segment_ID": rs.index,
                   "Ref_File": ref.name, "Ref_Score": rs.grade, "ML_Score": "", "ML_Confidence": "", "LLM_Score": "",
                   "Annotated_Grade": ss.grade, "Notes": ""}
            notes = []
            if do_ml:
                try:
                    mf = self.model_overrides.get(f"{q.name}/{rs.index}")
                    v, n = self.ml.predict(ss.code, rs.code, int(rs.grade), lang, mf)
                    row["ML_Score"] = "" if v is None else v
                    conf = getattr(self.ml.tl, "confidence", None)
                    if v is not None and conf is not None:
                        row["ML_Confidence"] = round(conf, 3)
                    fts = getattr(self.ml.tl, "features", None)
                    if fts:
                        with self._lock:
                            self.feat_rows.append({"Exam_Name": exam, "Student_ID": sid, "Question_ID": q.name,
                                                   "Segment_ID": rs.index, "Ref_Score": rs.grade,
                                                   "Model": self.ml.tl.model, "ML_Score": row["ML_Score"], **fts})
                    if n:
                        notes.append("ML: " + n)
                except Exception as e:
                    notes.append(f"ML error: {type(e).__name__}: {e}")
                    with self._lock:
                        self._ml_errors += 1
                        if self._ml_errors <= 3:
                            self.log(f"  ML error on {q.name}/{sid} segment {rs.index}: {type(e).__name__}: {e}")
            if do_llm:
                try:
                    row["LLM_Score"], fb = self.llm_estimate(adir, sid, ref, rs, ss, force)
                except LLMFatal:
                    raise
                except Exception as e:
                    notes.append(f"LLM error: {e}")
            row["Notes"] = " ; ".join(notes)
            row["Language"] = lang
            src = row["ML_Score"] if apply == "ml" else row["LLM_Score"] if apply == "llm" else ""
            if src != "":
                new_grades[rs.index] = src
            with self._lock:
                self.rows.append(row)
        if new_grades and cached:
            self.log(f"  {q.name}/{sid}: annotated file kept as is (use 'Write scores now' or 'Redo everything' to replace its grades)")
        elif new_grades:                              # option: ML / LLM scores become the grades of the annotated file
            for idx, v in new_grades.items():
                annotated = set_grade(annotated, idx, v)
            atomic_write(ann_path, annotated)

    def llm_estimate(self, adir: str, sid: str, ref: RefFile, rs: Segment, ss: Segment, force: bool):
        cache = os.path.join(adir, f"segment_{rs.index}", f"{sid}.llm.json")
        if os.path.exists(cache) and not force:
            try:
                with open(cache, encoding="utf-8") as fh:
                    d = json.load(fh)
                if d.get("ref_file") == ref.name:
                    return d["score"], d.get("feedback", "")
            except (OSError, ValueError, KeyError):
                pass                                  # unreadable cache (e.g. interrupted write): ask the LLM again
        if not ss.code.strip():
            score, fb = 0, "empty segment"
        else:
            user = prompts.ESTIMATE_USER.format(
                ref_code=ref.text, index=rs.index, n=len(ref.segments), max_score=rs.grade,
                ref_feedback=rs.feedback or "-", ref_segment=rs.code, student_segment=ss.code)
            score, fb = parse_score(self.llm.chat(prompts.ESTIMATE_SYSTEM, user), rs.grade)
        atomic_write(cache, json.dumps({"score": score, "feedback": fb, "ref_file": ref.name}))
        return score, fb

    # ------------------------------------------------------------------ run
    def run(self, exam_dir: str, do_ml: bool = True, do_llm: bool = True, force: bool = False,
            use_existing: Optional[bool] = None) -> str:
        exam = os.path.basename(os.path.normpath(exam_dir))
        self.ts = _res.stamp()
        if use_existing is None:
            use_existing = bool(self.cfg.get("use_existing_annotations", False))
        if do_ml:
            self.ml = MLScorer(self.cfg, self.base_dir, self.log)
            from modelcat import load_selection
            self.model_overrides = load_selection(exam_dir)
            if self.model_overrides:
                self.log(f"Model Selection: {len(self.model_overrides)} segment(s) use a model chosen in the Model Selection tab "
                         f"({', '.join(f'{k}={v}' for k, v in list(self.model_overrides.items())[:4])}"
                         f"{', ...' if len(self.model_overrides) > 4 else ''})")
        questions = self.discover(exam_dir)
        if not questions:
            raise RuntimeError("No question folders with RefCode files found in the selected folder.")
        if do_ml:
            have = sorted(self.ml.files)
            try:
                import features as _feat
                if _feat.embedding_backend() == "approximate":
                    self.log("NOTE: the sentence model all-MiniLM-L6-v2 is not available (pip install sentence-transformers "
                             "or fastembed), so the embedding features are approximated and ML scores will be less accurate.")
            except Exception:
                pass
            if not have:
                self.log(f"WARNING: no ML models (*_best_<score>.joblib) in {self.ml.dir} - ML scores will be empty.")
            else:
                need = sorted({int(s.grade) for q in questions for r in q.refs.values() for s in r.segments})
                miss = [n for n in need if n not in have]
                self.log(f"ML models for RefScores {have} loaded from {self.ml.dir}")
                if miss:
                    self.log(f"  no exact model for RefScores {miss}: the nearest model is used, rescaled (see Notes)")
        jobs = [(q, sid, p) for q in questions for sid, p in sorted(q.students.items())]
        self.log(f"Exam '{exam}': {len(questions)} questions, {len(jobs)} student files")
        done = [0]
        self.progress(0, len(jobs))

        def work(job):
            q, sid, p = job
            try:
                self.process_student(exam, q, sid, p, do_ml, do_llm, force, use_existing)
            except Stopped:
                return
            except LLMFatal as e:
                if not self.stop.is_set():
                    self.stop.set()
                    self.errors.append(f"LLM configuration problem: {e}")
                    self.log(f"STOPPED - the LLM refused the request: {e}\n  Check llm_url / api_key / model in appconfig.json.")
                return
            except Exception as e:
                msg = f"{q.name}/{sid}: {type(e).__name__}: {e}"
                self.errors.append(msg)
                self.log("  ERROR " + msg)
            with self._lock:
                done[0] += 1
                self.progress(done[0], len(jobs))
                if done[0] % 5 == 0 or done[0] == len(jobs):
                    self.log(f"  {done[0]}/{len(jobs)} student files done")

        with ThreadPoolExecutor(max_workers=max(1, int(self.cfg.get("llm_workers", 4)))) as ex:
            list(ex.map(work, jobs))
        if self.stop.is_set():
            self.log("Stopped; writing partial results.")
        out = self.write_results(exam_dir, exam, questions)
        try:
            self.export_final(exam_dir)
        except Exception as e:
            self.log(f"final score export failed: {e}")
        if self.errors:
            self.log(f"{len(self.errors)} student files failed - see Results/errors_<date>.txt")
        return out

    def apply_scores(self, exam_dir: str, source: str) -> int:
        """Write the ML or LLM scores of Results/segment_scores.csv as @grade into every annotated file."""
        key = {"ml": "ML_Score", "llm": "LLM_Score"}[source.lower()]
        sp = _res.latest(os.path.join(exam_dir, "Results"), "segment_scores")
        if not sp:
            raise RuntimeError("Results/segment_scores_<date>.csv not found - run the assessment first.")
        by = {}
        with open(sp, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r.get(key, "") != "":
                    by.setdefault((r["Question_ID"], r["Student_ID"]), {})[int(r["Segment_ID"])] = r[key]
        files = 0
        for (qn, sid), grades in by.items():
            ap = os.path.join(exam_dir, qn, "Assessment", f"{sid}.txt")
            if not os.path.exists(ap):
                continue
            t = read_text(ap)
            n = len(parse_segments(t)[1])
            for idx, v in grades.items():
                if idx <= n:
                    t = set_grade(t, idx, v)
            atomic_write(ap, t)
            files += 1
        try:
            self.export_final(exam_dir)
        except Exception as e:
            self.log(f"final score export failed: {e}")
        self.log(f"{key} written as grades into {files} annotated files")
        return files

    # ------------------------------------------------------------------ final (manually graded) scores
    def export_final(self, exam_dir: str) -> str:
        """Build Results/final_scores.csv + Output_Final.csv from the (possibly hand-edited) annotated files."""
        exam = os.path.basename(os.path.normpath(exam_dir))
        out = os.path.join(exam_dir, "Results")
        os.makedirs(out, exist_ok=True)
        ts = getattr(self, "ts", None) or _res.stamp()
        auto = {}
        sp = _res.latest(out, "segment_scores")
        if sp:
            with open(sp, newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    auto[(r["Student_ID"], r["Question_ID"], r["Segment_ID"])] = r
        questions = self.discover(exam_dir)
        rows = []
        for q in questions:
            for sid, p in sorted(q.students.items()):
                ap = os.path.join(q.path, "Assessment", f"{sid}.txt")
                if not os.path.exists(ap):
                    continue
                ref = self.pick_ref(q, read_text(p))
                _, segs = parse_segments(read_text(ap))
                if len(segs) != len(ref.segments):
                    self.log(f"  skipped {q.name}/{sid}: {len(segs)} markers, expected {len(ref.segments)}")
                    continue
                for rs, ss in zip(ref.segments, segs):
                    a = auto.get((sid, q.name, str(rs.index)), {})
                    rows.append({"Exam_Name": exam, "Student_ID": sid, "Question_ID": q.name,
                                 "Segment_ID": rs.index, "Ref_File": ref.name, "Ref_Score": rs.grade,
                                 "Final_Grade": ss.grade, "ML_Score": a.get("ML_Score", ""),
                                 "LLM_Score": a.get("LLM_Score", ""),
                                 "Notes": "grade exceeds max" if ss.grade > rs.grade else ""})
        rows.sort(key=lambda r: (natural_key(r["Question_ID"]), r["Student_ID"], r["Segment_ID"]))
        self._csv(_res.path(out, "final_scores", ts),
                  ["Exam_Name", "Student_ID", "Question_ID", "Segment_ID", "Ref_File", "Ref_Score",
                   "Final_Grade", "ML_Score", "LLM_Score", "Notes"], rows)
        qmax = {q.name: sum(s.grade for s in q.refs[q.default_ref].segments) for q in questions}
        self._wide(_res.path(out, "Output_Final", ts), "Final_Grade", rows, questions, qmax)
        self.log(f"Final scores written to {out} ({len(rows)} segment rows, {ts})")
        return out

    # ------------------------------------------------------------------ outputs
    def write_results(self, exam_dir: str, exam: str, questions: List[Question]) -> str:
        out = os.path.join(exam_dir, "Results")
        os.makedirs(out, exist_ok=True)
        rows = sorted(self.rows, key=lambda r: (natural_key(r["Question_ID"]), r["Student_ID"], r["Segment_ID"]))
        cols = ["Exam_Name", "Student_ID", "Question_ID", "Segment_ID", "Ref_File", "Ref_Score",
                "ML_Score", "ML_Confidence", "LLM_Score", "Annotated_Grade", "Language", "Notes"]
        ts = self.ts
        self._csv(_res.path(out, "segment_scores", ts), cols, rows)

        # consolidated per (exam, student, question)
        qmax = {}
        for q in questions:
            qmax[q.name] = sum(s.grade for s in q.refs[q.default_ref].segments)
        qrows: Dict[tuple, dict] = {}
        for r in rows:
            k = (r["Student_ID"], r["Question_ID"])
            d = qrows.setdefault(k, {"Exam_Name": exam, "Student_ID": r["Student_ID"], "Question_ID": r["Question_ID"],
                                     "Ref_File": r["Ref_File"], "Max_Score": 0, "ML_Score": 0, "LLM_Score": 0})
            d["Max_Score"] += r["Ref_Score"]
            d["ML_Score"] += r["ML_Score"] or 0
            d["LLM_Score"] += r["LLM_Score"] or 0
        qlist = sorted(qrows.values(), key=lambda d: (natural_key(d["Question_ID"]), d["Student_ID"]))
        self._csv(_res.path(out, "question_scores", ts),
                  ["Exam_Name", "Student_ID", "Question_ID", "Ref_File", "Max_Score", "ML_Score", "LLM_Score"], qlist)

        elist = {}
        for d in qlist:
            e = elist.setdefault(d["Student_ID"], {"Exam_Name": exam, "Student_ID": d["Student_ID"],
                                                   "ML_Total": 0, "LLM_Total": 0})
            e["ML_Total"] += d["ML_Score"]
            e["LLM_Total"] += d["LLM_Score"]
        self._csv(_res.path(out, "exam_scores", ts), ["Exam_Name", "Student_ID", "ML_Total", "LLM_Total"],
                  [elist[k] for k in sorted(elist)])

        # the two wide files in the layout of Output_example.csv
        self._wide(_res.path(out, "Output_ML", ts), "ML_Score", rows, questions, qmax)
        self._wide(_res.path(out, "Output_LLM", ts), "LLM_Score", rows, questions, qmax)
        if self.feat_rows and self.cfg.get("save_features", True):
            names = []
            for r in self.feat_rows:
                names += [k for k in r if k not in names]
            fr = sorted(self.feat_rows, key=lambda r: (natural_key(r["Question_ID"]), r["Student_ID"], r["Segment_ID"]))
            self._csv(_res.path(out, "features", ts), names, fr)
        if self.errors:
            with open(_res.path(out, "errors", ts, "txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(self.errors))
        mlv = [r["ML_Score"] for r in rows if r["ML_Score"] != ""]
        if len(mlv) >= 5 and sum(1 for v in mlv if v == 0) >= 0.7 * len(mlv):
            self.log(f"WARNING: {sum(1 for v in mlv if v == 0)} of {len(mlv)} ML scores are 0. The models were trained on the "
                     "original feature extractor; the built-in one gives different feature values. Compare "
                     f"Results/features_{ts}.csv with your training data, or plug in your extractor "
                     "(custom_feature_extractor in appconfig.json, see README).")
        self.log(f"Results written to {out}")
        return out

    @staticmethod
    def _csv(path, cols, rows):
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    @staticmethod
    def _wide(path, key, rows, questions, qmax):
        qn = [q.name for q in questions]
        header = ["Student ID"]
        for n in qn:
            header += [n, f"{n} Scores"]
        header.append("Total Grade")
        by = {}
        for r in rows:
            by.setdefault(r["Student_ID"], {}).setdefault(r["Question_ID"], []).append(r)
        lines = []
        ref_line, total = ["RefCode"], 0
        for q in questions:
            segs = q.refs[q.default_ref].segments
            tot = sum(s.grade for s in segs)
            total += tot
            ref_line += [fmt(tot), "".join(fmt(s.grade) + " " for s in segs)]
        lines.append(ref_line + [fmt(total)])
        for sid in sorted(by):
            line, total = [sid], 0
            for q in questions:
                rs = sorted(by[sid].get(q.name, []), key=lambda r: r["Segment_ID"])
                if not rs:
                    line += ["", ""]
                    continue
                vals = [r[key] for r in rs]
                tot = sum(v for v in vals if v != "")
                total += tot
                line += [fmt(tot), "".join(fmt(v) + " " for v in vals)]
            lines.append(line + [fmt(total)])
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(lines)
