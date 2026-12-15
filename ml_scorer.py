"""Loads the *_best_<RefScore>.joblib models from MLModels and predicts a segment score."""
from __future__ import annotations

import glob
import importlib.util
import os
import re
import sys
import threading
import warnings
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

import features as feat

DEFAULT_FEATURES = [
    'CFG_GraphletSampling_Similarity', 'AST_GraphletSampling_Similarity',
    'CFG_NeighborhoodHash_Similarity', 'CFG_Propagation_Similarity',
    'CFG_Embedding_Cosine_Distance', 'AST_PyramidMatch_Similarity',
    'DDG_GraphletSampling_Similarity', 'DDG_Propagation_Similarity',
    'DDG_Embedding_Cosine_Distance', 'F_Operands_Operators',
    'CFG_Embedding_Euclidean_Distance', 'DDG_PyramidMatch_Similarity',
    'AST_Embedding_Euclidean_Distance', 'AST_Embedding_Cosine_Distance',
    'AST_NeighborhoodHash_Similarity', 'DDG_NeighborhoodHash_Similarity',
    'DDG_Embedding_Euclidean_Distance', 'CFG_GED', 'CFG_ShortestPath_Similarity',
    'CFG_PyramidMatch_Similarity', 'F_DDG_Var_Count', 'AST_Propagation_Similarity',
    'CFG_WeisfeilerLehmanOA_Similarity', 'AST_GED', 'DDG_GED']

# Random in the training notebook too (see README); retrained models may leave them out.
RETIRED_FEATURES = ('DDG_GED', 'AST_PyramidMatch_Similarity')


def default_features(n_inputs: Optional[int]) -> List[str]:
    """Feature list for a model saved WITHOUT feature names, chosen by its number of inputs: all 25, or without both
    retired features (training order kept). 24 is refused: it is not known which one of the two was left out."""
    if n_inputs is None or n_inputs == len(DEFAULT_FEATURES):
        return list(DEFAULT_FEATURES)
    reduced = [f for f in DEFAULT_FEATURES if f not in RETIRED_FEATURES]
    if n_inputs == len(reduced):
        return reduced
    raise ValueError(f"the model expects {n_inputs} features but was saved without their names, so it is unknown which "
                     "features they are; save the feature list with it (bundle key 'features', or train it on a "
                     "pandas DataFrame)")


def _register_xgb_wrapper():
    """The training script pickled its XGBClassifier_ / CatBoostClassifier_ / RoundedRegressor wrappers from
    __main__; recreate them so such models load. The exact training classes live in cage_wrappers.py (next to
    this file); the inline XGBClassifier_ below is only a fallback when that module is missing."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import cage_wrappers
        cage_wrappers.register_in_main()
        return
    except Exception:
        pass
    try:
        from sklearn.base import BaseEstimator, ClassifierMixin
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier
    except Exception:
        return

    class XGBClassifier_(BaseEstimator, ClassifierMixin):
        def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1):
            self.n_estimators, self.max_depth, self.learning_rate = n_estimators, max_depth, learning_rate

        def fit(self, X, y):
            self.le_ = LabelEncoder().fit(y)
            self.classes_ = self.le_.classes_
            self.model_ = XGBClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                        learning_rate=self.learning_rate, random_state=42, n_jobs=-1)
            self.model_.fit(X, self.le_.transform(y))
            return self

        def predict(self, X):
            return self.le_.inverse_transform(self.model_.predict(X).astype(int))

        def predict_proba(self, X):
            return self.model_.predict_proba(X)

    main = sys.modules.get("__main__")
    if main is not None and not hasattr(main, "XGBClassifier_"):
        main.XGBClassifier_ = XGBClassifier_


def scan_models(directory: str) -> Dict[int, str]:
    """{RefScore: path} of every *_best_<RefScore>.joblib in the directory."""
    out: Dict[int, str] = {}
    for p in glob.glob(os.path.join(directory, "*_best_*.joblib")):
        mm = re.search(r"_best_(\d+)\.joblib$", os.path.basename(p))
        if mm:
            out[int(mm.group(1))] = p
    return out


class MLScorer:
    def __init__(self, cfg: dict, base_dir: str, log=print):
        self.cfg, self.log = cfg, log
        d = cfg.get("ml_models_dir", "MLModels")
        self.dir = d if os.path.isabs(d) else os.path.join(base_dir, d)
        self.files: Dict[int, str] = scan_models(self.dir)
        self._bundles: Dict[int, dict] = {}
        self._bad: Dict[int, str] = {}            # models that failed to load / predict in this run
        self._lock = threading.Lock()
        self.tl = threading.local()               # features / model of the last prediction made by this thread
        _register_xgb_wrapper()
        self.custom = self._load_custom(cfg.get("custom_feature_extractor"), base_dir)
        if not self.files:
            self.log(f"WARNING: no *_best_<score>.joblib models found in {self.dir}")

    @staticmethod
    def _load_custom(spec, base_dir):
        """spec = "path/to/file.py:function_name" ; function(student_code, ref_code, feature_names) -> dict"""
        if not spec:
            return None
        path, _, fn = spec.partition(":")
        path = path if os.path.isabs(path) else os.path.join(base_dir, path)
        s = importlib.util.spec_from_file_location("custom_extractor", path)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        return getattr(mod, fn or "extract_features")

    # -------------------------------------------------------------- model lookup
    def _path(self, key) -> str:
        return key if isinstance(key, str) else self.files[key]

    def _score_of(self, key) -> int:
        """RefScore a model was trained for (int key = best model of that score; str key = a chosen file)."""
        if not isinstance(key, str):
            return key
        try:
            rs = self._bundle(key).get("reference_score")
            if rs:
                return int(rs)
        except Exception:
            pass
        m = re.search(r"_(\d+)\.joblib$", key)
        return int(m.group(1)) if m else 0

    def chosen(self, model_file: Optional[str]):
        """Key for an explicitly chosen model file (None when it is missing)."""
        if not model_file:
            return None
        p = model_file if os.path.isabs(model_file) else os.path.join(self.dir, model_file)
        return p if os.path.isfile(p) else None

    def resolve(self, ref_score: int) -> Tuple[Optional[int], str]:
        """Model score to use for ref_score (exact, else nearest working one) and a note."""
        ok = {k: v for k, v in self.files.items() if k not in self._bad}
        if not ok:
            return None, "no ML models" if not self.files else "no working ML model"
        if ref_score in ok:
            return ref_score, ""
        near = min(ok, key=lambda k: (abs(k - ref_score), k))
        return near, f"no model for RefScore {ref_score}; used model {near} rescaled"

    def _fail_hint(self, ms: int, err: Exception) -> str:
        """Readable reason for a model that cannot be used (XGBoost files need the xgboost version that saved them)."""
        msg = f"{type(err).__name__}: {str(err)[:150]}"
        if "xgboost" in type(err).__module__.lower() or "XGBoost" in type(err).__name__ or "xgboost" in str(err).lower():
            try:
                import re as _re
                import xgboost
                data = open(self._path(ms), "rb").read()
                mm = _re.search(rb"version\[#L\x00{7}\x03i(.)i(.)i(.)", data)
                saved = ".".join(str(ord(b)) for b in mm.groups()) if mm else "?"
                msg += (f" - the model was saved with xgboost {saved}, installed is {xgboost.__version__}; "
                        f"fix: pip install -U xgboost")
            except Exception:
                pass
        return msg

    def _load_file(self, path):
        """joblib.load; classes pickled from the training script's __main__ that we do not know are replaced by a
        generic stand-in (delegating to model_/estimator_/model) and the load is retried."""
        import re as _re
        for _ in range(5):
            try:
                return joblib.load(path)
            except AttributeError as e:
                # Python <= 3.13: "Can't get attribute 'X' on <module '__main__' ...>"
                # Python 3.14:    "module '__main__' has no attribute 'X'"
                m = (_re.search(r"Can't get attribute '(\w+)' on <module '__main__'", str(e))
                     or _re.search(r"module '__main__' has no attribute '(\w+)'", str(e)))
                main = sys.modules.get("__main__")
                if not m or main is None:
                    raise
                name = m.group(1)

                class _Stand:
                    def __init__(self, *a, **k):
                        pass

                    def _inner(self):
                        for n in ("model_", "estimator_", "model", "clf_", "clf"):
                            if n in self.__dict__:
                                return self.__dict__[n]
                        raise AttributeError(f"unknown custom class {name}: no inner model found")

                    def predict(self, X):
                        r = self._inner().predict(X)
                        le = self.__dict__.get("le_")
                        return le.inverse_transform(r.astype(int)) if le is not None else r

                    def predict_proba(self, X):
                        return self._inner().predict_proba(X)

                _Stand.__name__ = name
                _Stand.__qualname__ = name
                _Stand.__module__ = "__main__"
                setattr(main, name, _Stand)
        return joblib.load(path)

    @staticmethod
    def _patch_sklearn_compat(obj, seen=None):
        """Models pickled by an older scikit-learn can lack attributes newer versions expect (e.g. SimpleImputer._fill_dtype
        -> "AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'"). Fill them in, recursively."""
        seen = set() if seen is None else seen
        if id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, np.ndarray)):
            return
        seen.add(id(obj))
        if type(obj).__name__ in ("SimpleImputer", "KNNImputer", "IterativeImputer"):
            st = getattr(obj, "statistics_", None)
            if st is not None and not hasattr(obj, "_fill_dtype"):
                obj._fill_dtype = getattr(st, "dtype", np.dtype(float))
        kids = []
        if isinstance(obj, (list, tuple)):
            kids = list(obj)
        elif isinstance(obj, dict):
            kids = list(obj.values())
        elif hasattr(obj, "__dict__"):
            kids = list(vars(obj).values())
        for k in kids:
            if isinstance(k, (list, tuple, dict)) or hasattr(k, "__dict__"):
                MLScorer._patch_sklearn_compat(k, seen)

    def _bundle(self, model_score) -> dict:
        with self._lock:
            if model_score not in self._bundles:
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    b = self._load_file(self._path(model_score))
                ver = [w for w in wl if "InconsistentVersion" in type(w.message).__name__]
                if ver and not getattr(self, "_ver_noted", False):
                    self._ver_noted = True
                    import sklearn
                    self.log(f"NOTE: the ML models were saved with another scikit-learn version than the installed "
                             f"{sklearn.__version__} (details: {str(ver[0].message).split(' This might')[0]}). "
                             "They usually still work; for results identical to training use the version they were "
                             "saved with (see README, 'scikit-learn version').")
                if not isinstance(b, dict):
                    b = {"model": b}
                m = b["model"]
                self._patch_sklearn_compat(m)
                b["features"] = self._feature_list(b, m, model_score)
                self._bundles[model_score] = b
            return self._bundles[model_score]

    def _feature_list(self, b: dict, m, model_score) -> List[str]:
        """Features (and their order) the model was trained on: the model's own feature names win over the bundle's
        'features' list (they can disagree when a bundle was saved with a stale list), then the bundle list, then the
        built-in list matching the model's number of inputs."""
        own = getattr(m, "feature_names_in_", None)
        listed = b.get("features")
        n_in = getattr(m, "n_features_in_", None)
        name = os.path.basename(self._path(model_score))
        if own is not None:
            own = [str(f) for f in own]
            if listed and list(listed) != own:
                self.log(f"NOTE: {name}: its 'features' list differs from the features the model was trained on; "
                         f"the model's own {len(own)} features are used.")
            return own
        if listed:
            if n_in is not None and len(listed) != n_in:
                raise ValueError(f"{name}: the bundle lists {len(listed)} features but the model expects {n_in}")
            return list(listed)
        return default_features(n_in)

    # -------------------------------------------------------------- prediction
    def predict(self, student_code: str, ref_code: str, ref_score: int, language: Optional[str] = None,
                model_file: Optional[str] = None) -> Tuple[Optional[float], str]:
        self.tl.features, self.tl.model, self.tl.confidence = None, None, None
        if not student_code.strip():
            return 0, "empty student segment"
        skipped = []
        pick = self.chosen(model_file)
        if model_file and pick is None:
            skipped.append(f"chosen model {model_file} not found; default model used")
        while True:
            if pick is not None and pick not in self._bad:
                ms, note = pick, ""
            else:
                if pick is not None:
                    skipped.append(f"chosen model {os.path.basename(pick)} unusable; default model used")
                    pick = None
                ms, note = self.resolve(ref_score)
            if ms is None:
                return None, " | ".join(skipped + [note])
            try:
                pred = self._predict_with(ms, student_code, ref_code, ref_score, language)
            except Exception as e:
                reason = self._fail_hint(ms, e)
                with self._lock:
                    first = ms not in self._bad
                    self._bad[ms] = reason
                if first:
                    self.log(f"ML model {ms} cannot be used and is skipped from now on: {reason}")
                skipped.append(f"model {os.path.basename(ms) if isinstance(ms, str) else ms} failed ({reason[:120]})")
                continue
            return pred[0], " | ".join(skipped + ([note] if note else []) + pred[1])

    def _predict_with(self, ms, student_code, ref_code, ref_score, language):
        b = self._bundle(ms)
        names = b["features"]
        if self.custom is not None:
            f = self.custom(student_code, ref_code, names)
            fnotes: List[str] = []
        else:
            f, fnotes = feat.extract_features(student_code, ref_code, names, language or self.cfg.get("language", "auto"), self.cfg)
        X = pd.DataFrame([[f.get(n, 0.0) for n in names]], columns=names).fillna(0.0)
        raw = float(b["model"].predict(X)[0])
        base0 = self._score_of(ms)
        pr = None
        try:                      # hard-voting ensembles have no predict_proba
            pr = np.asarray(b["model"].predict_proba(X)[0], dtype=float)
        except Exception:
            pass
        conf = float(pr.max() / pr.sum()) if pr is not None and pr.sum() > 0 else None
        if base0 != ref_score and base0 > 0 and pr is not None:
            # model of another RefScore: the expected class value is smoother than the arg-max after rescaling
            # (arg-max of a 1-point model scaled to 0..14 or 14-point model scaled to 0..1 collapses to 0)
            try:
                cl = np.asarray(getattr(b["model"], "classes_", range(len(pr))), dtype=float)
                if len(pr) == len(cl) and pr.sum() > 0:
                    raw = float((pr * cl).sum() / pr.sum())
            except Exception:
                pass
        self.tl.confidence = conf
        self.tl.features, self.tl.model = {n: f.get(n, 0.0) for n in names}, (os.path.basename(ms) if isinstance(ms, str) else ms)
        pred = raw
        base = self._score_of(ms)
        if base != ref_score and base > 0:
            pred = pred * ref_score / base
        pred = int(round(max(0.0, min(float(ref_score), pred))))
        return pred, (["feature issues: " + "; ".join(fnotes[:3])] if fnotes else [])
