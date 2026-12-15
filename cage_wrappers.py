"""Model wrapper classes shared by training (Colab) and CAGE-AI (loading).

Why a separate module: classes defined in a notebook cell are pickled as __main__.<Name>, so
every program that loads the .joblib must recreate them in its own __main__. When both sides
import the classes from this module instead, the pickles reference cage_wrappers.<Name> and
load anywhere this file is importable.

Training (Colab):  put this file next to the notebook (or in sys.path) and replace the three
                   class definitions with  `from cage_wrappers import *`.  Retrain/re-save.
CAGE-AI:           put this file next to ml_scorer.py. For models ALREADY saved from __main__,
                   call register_in_main() once before joblib.load (see ml_scorer patch notes).
"""
import inspect
import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42


def _fill_missing_init_params(obj):
    for k, p in inspect.signature(type(obj).__init__).parameters.items():
        if k != "self" and k not in obj.__dict__:
            setattr(obj, k, p.default)


class XGBClassifier_(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1,
                 subsample=1.0, colsample_bytree=1.0, min_child_weight=1.0,
                 gamma=0.0, reg_alpha=0.0, reg_lambda=1.0, class_weight=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.class_weight = class_weight

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.model_ = XGBClassifier(
            n_estimators=int(self.n_estimators), max_depth=int(self.max_depth),
            learning_rate=float(self.learning_rate), subsample=float(self.subsample),
            colsample_bytree=float(self.colsample_bytree),
            min_child_weight=float(self.min_child_weight), gamma=float(self.gamma),
            reg_alpha=float(self.reg_alpha), reg_lambda=float(self.reg_lambda),
            random_state=RANDOM_STATE, n_jobs=1)
        sw = compute_sample_weight("balanced", y) if self.class_weight == "balanced" else None
        self.model_.fit(X, self.le_.transform(y), sample_weight=sw)
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.model_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_

    def __getstate__(self):
        state = self.__dict__.copy()
        if "model_" in state:
            m = state.pop("model_")
            state["_xgb_params"] = m.get_params()
            state["_xgb_json"] = bytes(m.get_booster().save_raw(raw_format="json"))
        return state

    def __setstate__(self, state):
        # This is the method CAGE-AI's stand-in is missing: without it model_ is never rebuilt
        # from _xgb_json, hence "'XGBClassifier_' object has no attribute 'model_'".
        from xgboost import XGBClassifier
        state = dict(state)
        xgb_json = state.pop("_xgb_json", None)
        xgb_params = state.pop("_xgb_params", None) or {}
        self.__dict__.update(state)
        _fill_missing_init_params(self)
        if xgb_json is not None:
            m = XGBClassifier(**xgb_params)
            m.load_model(bytearray(xgb_json))
            self.model_ = m


class RoundedRegressor(BaseEstimator, ClassifierMixin):
    def __init__(self, regressor=None):
        self.regressor = regressor

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.regressor_ = clone(self.regressor).fit(X, np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        p = np.clip(self.regressor_.predict(X), self.classes_[0], self.classes_[-1])
        return self.classes_[np.abs(p[:, None] - self.classes_[None, :]).argmin(axis=1)]

    @property
    def feature_importances_(self):
        return self.regressor_.feature_importances_

    @property
    def coef_(self):
        return self.regressor_.coef_


class CatBoostClassifier_(BaseEstimator, ClassifierMixin):
    """Unpickling needs the `catboost` package installed (model_ is a catboost.core object)."""

    def __init__(self, iterations=200, depth=6, learning_rate=0.1, l2_leaf_reg=3.0,
                 random_strength=1.0, bagging_temperature=1.0, auto_class_weights="Balanced"):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.auto_class_weights = auto_class_weights

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.model_ = CatBoostClassifier(
            iterations=int(self.iterations), depth=int(self.depth),
            learning_rate=float(self.learning_rate), l2_leaf_reg=float(self.l2_leaf_reg),
            random_strength=float(self.random_strength),
            bagging_temperature=float(self.bagging_temperature),
            loss_function="MultiClass" if len(self.classes_) > 2 else "Logloss",
            auto_class_weights=self.auto_class_weights, random_seed=RANDOM_STATE,
            thread_count=1, verbose=0, allow_writing_files=False)
        self.model_.fit(X, self.le_.transform(y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(np.asarray(self.model_.predict(X)).ravel().astype(int))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.get_feature_importance()

    def __setstate__(self, state):
        self.__dict__.update(state)
        _fill_missing_init_params(self)


__all__ = ["XGBClassifier_", "RoundedRegressor", "CatBoostClassifier_"]


def register_in_main():
    """Make models pickled from a notebook (__main__.<Name>) loadable: call before joblib.load."""
    main = sys.modules.get("__main__")
    if main is None:
        return
    for name in __all__:
        setattr(main, name, globals()[name])   # overwrite older stand-ins on purpose
