"""Regression tests.  Run from the app folder:  python -m unittest discover -s tests -v"""
import os
import random
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import segments as S  # noqa: E402

REF = "int sum = 0;\nfor (int i = 0; i < a.length; i++) {\n    if (a[i] % 2 == 0) {\n        sum = sum + a[i];\n    }\n}\nreturn sum;"
STU = "int s = 0;\nint k = 0;\nwhile (k < a.length) {\n    if (a[k] % 2 == 1) {\n        s += a[k];\n    }\n    k++;\n}\nreturn s;"

# Values produced by the original feature extractor (the training-script port). If one of these changes, the ML
# models see different numbers than they were trained on - only change them on purpose, after retraining.
GOLDEN = {
    "CFG_GraphletSampling_Similarity": 0.9286281800082395,
    "AST_GraphletSampling_Similarity": 0.9918325218938644,
    "CFG_NeighborhoodHash_Similarity": 0.03508771929824561,
    "CFG_Propagation_Similarity": 43.0,
    "DDG_GraphletSampling_Similarity": 0.2819378894270668,
    "DDG_Propagation_Similarity": 101.0,
    "F_Operands_Operators": 0.0,
    "AST_NeighborhoodHash_Similarity": 0.4000000000000001,
    "DDG_NeighborhoodHash_Similarity": 0.24444444444444446,
    "CFG_GED": 18.0,
    "CFG_ShortestPath_Similarity": 0.13483997249264842,
    "F_DDG_Var_Count": 0.0,
    "AST_Propagation_Similarity": 21.0,
    "CFG_WeisfeilerLehmanOA_Similarity": 5.0,
    "AST_GED": 4.0,
}

ANNOTATED = ("int f() {\n/** ASSESSMENT\n * @grade 2 pts\n * @feedback ok\n */\n    int x = 0;\n"
             "/** ASSESSMENT\n * @grade 3 pts\n * @feedback loop\n */\n    for (;;) {\n        x++;\n    }\n}\n")


class FeatureParity(unittest.TestCase):
    def test_golden_values(self):
        import features as F
        out, notes = F.extract_features(STU, REF, list(GOLDEN), "java")
        self.assertEqual(notes, [])
        for k, v in GOLDEN.items():
            self.assertAlmostEqual(out[k], v, places=12, msg=k)

    def test_deterministic_and_cached(self):
        import features as F
        a, _ = F.extract_features(STU, REF, list(GOLDEN), "java")
        b, _ = F.extract_features(STU, REF, list(GOLDEN), "java")
        self.assertEqual(a, b)
        self.assertIs(F.side_for(REF, "java"), F.side_for(REF, "java"))

    def test_feature_list_for_retrained_models(self):
        from ml_scorer import DEFAULT_FEATURES, RETIRED_FEATURES, default_features
        self.assertEqual(len(DEFAULT_FEATURES), 25)
        self.assertEqual(default_features(25), DEFAULT_FEATURES)
        with self.assertRaises(ValueError):          # which one of the two was dropped is unknown
            default_features(24)
        reduced = default_features(23)
        self.assertTrue(all(f not in reduced for f in RETIRED_FEATURES))
        self.assertEqual(reduced, [f for f in DEFAULT_FEATURES if f in reduced])      # training order kept
        with self.assertRaises(ValueError):
            default_features(22)

    def test_lru_evicts_oldest_only(self):
        import features as F
        c = F._LRU(2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")
        c.put("c", 3)
        self.assertEqual((c.get("a"), c.get("b"), c.get("c")), (1, None, 3))


class Segments(unittest.TestCase):
    def test_brace_pairs_match_reference_scan(self):
        rnd = random.Random(7)
        for _ in range(300):
            t = "".join(rnd.choice("{}{} ab\nif (x) {") for _ in range(rnd.randint(0, 120)))
            pairs = S._brace_pairs(t)
            for i, ch in enumerate(t):
                if ch == "{":
                    self.assertEqual(pairs.get(i, -1), S.matching_brace(t, i))

    def test_control_body_check(self):
        bad = "void f() {\n  if (a) {\n/** ASSESSMENT\n * @grade 1 pts\n */\n    x();\n  }\n}\n"
        self.assertEqual(S.markers_in_control_bodies(bad), 1)
        self.assertEqual(S.markers_in_control_bodies(ANNOTATED), 0)

    def test_parse_and_set_grade(self):
        _, segs = S.parse_segments(ANNOTATED)
        self.assertEqual([s.grade for s in segs], [2, 3])
        t = S.set_grade(ANNOTATED, 2, 1.5)
        self.assertEqual([s.grade for s in S.parse_segments(t)[1]], [2, 1.5])
        self.assertEqual(S.set_grade(t, 2, 3), ANNOTATED)

    def test_atomic_write_and_read_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "S1.txt")
            S.atomic_write(p, "a\nb\n")
            with open(p, "rb") as fh:
                self.assertEqual(fh.read(), ("a\nb\n".replace("\n", os.linesep)).encode())
            S.atomic_write(p, "çğış\n".encode("cp1254"))
            self.assertEqual(S.read_text(p), "çğış\n")
            self.assertEqual(os.listdir(d), ["S1.txt"])

    def test_ref_segments_cache_sees_changes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "RefCode.txt")
            S.atomic_write(p, ANNOTATED)
            self.assertEqual(len(S.ref_segments(p)), 2)
            S.atomic_write(p, ANNOTATED + "/** ASSESSMENT\n * @grade 1 pts\n */\nreturn;\n")
            self.assertEqual(len(S.ref_segments(p)), 3)


SPLIT_REF = """public static int sumEven(int[] a) {
/** ASSESSMENT
 * @grade 3 pts
 * @feedback init
 */
    int sum = 0;
/** ASSESSMENT
 * @grade 5 pts
 * @feedback loop
 */
    for (int i = 0; i < a.length; i++) {
        if (a[i] % 2 == 0) {
            sum = sum + a[i];
        }
    }
/** ASSESSMENT
 * @grade 4 pts
 * @feedback return
 */
    return sum;
}
"""


class Splitting(unittest.TestCase):
    def segs(self, student):
        import splitter
        return [" ".join(s.code.split()) for s in S.parse_segments(splitter.annotate(student, SPLIT_REF, {}))[1]]

    def test_multiline_comment_with_brace(self):
        seg = self.segs("public static int sumEven(int[] a) {\n    int sum = 0;\n    /* tried\n    while (x) { return 1;\n"
                        "    did not work */\n    for (int i = 0; i < a.length; i++) {\n        sum += a[i];\n    }\n"
                        "    return sum;\n}\n")
        self.assertTrue(seg[1].startswith("for ("), seg)
        self.assertTrue(seg[2].startswith("return sum;"), seg)

    def test_method_inside_class_with_helper(self):
        seg = self.segs("public class Solution {\n    static boolean even(int x) { return x % 2 == 0; }\n"
                        "    public static int sumEven(int[] a) {\n        int sum = 0;\n"
                        "        for (int i = 0; i < a.length; i++) {\n            if (even(a[i])) sum += a[i];\n        }\n"
                        "        return sum;\n    }\n}\n")
        self.assertEqual(seg[0], "int sum = 0;")
        self.assertTrue(seg[1].startswith("for ("), seg)
        self.assertTrue(seg[2].startswith("return sum;"), seg)

    def test_recursive_call_is_not_a_declaration(self):
        import smartsplit
        lines = ["public static int sumEven(int[] a) {", "    int r = sumEven(b);", "    sumEven(b);",
                 "    return sumEven(c);", "}"]
        self.assertEqual(smartsplit.method_start(lines, "sumEven"), 0)
        self.assertEqual(smartsplit.ref_method_name(SPLIT_REF), "sumEven")

    def test_mask_keeps_lines_without_multiline_comments(self):
        import smartsplit
        lines = ["int x = 0; // a { b", 'String s = "/* not a comment";', "/* one line */ y++;", "z--; /* start",
                 "  { inside", "end */ w++;"]
        out = smartsplit.mask_comments(lines)
        self.assertEqual(out[:3], lines[:3])
        self.assertEqual(out[3].rstrip(), "z--;")
        self.assertEqual(out[4].strip(), "")
        self.assertEqual(out[5].strip(), "w++;")


class EditorIndexing(unittest.TestCase):
    def test_tk_index(self):
        try:
            import browser
        except ImportError:
            self.skipTest("tkinter not available")
        text = "ab\n\ncde\nf"
        st = browser.line_starts(text)
        for off, idx in ((0, "1.0"), (2, "1.2"), (3, "2.0"), (4, "3.0"), (6, "3.2"), (8, "4.0"), (9, "4.1")):
            self.assertEqual(browser.tk_index(off, st), idx)


if __name__ == "__main__":
    unittest.main()
