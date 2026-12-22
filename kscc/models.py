"""베이스라인 모델 정의.

파이프라인 단계 이름('log', 'rf', 'xgb', 'cat')은 tuning.py의 탐색 공간 키와
맞물려 있으므로 바꾸지 않는다.

클래스 불균형: 네 모델 모두 양성(당뇨)에 가중치를 준다.
  Logistic, RF  class_weight='balanced'
  XGBoost       scale_pos_weight = 음성 수 / 양성 수 (train 기준)
  CatBoost      auto_class_weights='Balanced'
가중치를 주면 예측 확률이 실제 유병률보다 높게 나오므로, 확률 자체를
쓰려면(보정 곡선, 리스크 점수) evaluation.calibrate 로 보정한다.
"""
import inspect

import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .preprocessing import build_logistic_preprocessor, build_tree_preprocessor

# scikit-learn 최신 버전은 penalty 인자를 없애고 l1_ratio(0 = L2)만 받는다.
LOGISTIC_HAS_PENALTY = "penalty" in inspect.signature(LogisticRegression).parameters
L2_KWARGS = {"penalty": "l2"} if LOGISTIC_HAS_PENALTY else {"l1_ratio": 0.0}


def pos_weight(y):
    """음성 수 / 양성 수."""
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def build_logistic(X):
    """L2(Ridge) 로지스틱 회귀."""
    return Pipeline([
        ("pre", build_logistic_preprocessor(X)),
        ("log", LogisticRegression(**L2_KWARGS, max_iter=1000,
                                   class_weight="balanced", solver="saga")),
    ])


def build_random_forest(X):
    return Pipeline([
        ("preprocessor", build_tree_preprocessor(X)),
        ("rf", RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE,
                                      class_weight="balanced")),
    ])


def build_xgboost(X, y):
    return Pipeline([
        ("preprocessor", build_tree_preprocessor(X)),
        ("xgb", XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4,
                              scale_pos_weight=pos_weight(y),
                              random_state=RANDOM_STATE, eval_metric="logloss")),
    ])


def build_catboost(X):
    return Pipeline([
        ("preprocessor", build_tree_preprocessor(X)),
        ("cat", CatBoostClassifier(iterations=200, learning_rate=0.05, depth=4,
                                   auto_class_weights="Balanced",
                                   eval_metric="AUC", random_seed=RANDOM_STATE,
                                   verbose=False)),
    ])


def build_baseline_models(X, y):
    """{이름: 학습 전 파이프라인} 딕셔너리. y는 XGBoost 가중치 계산용 (train)."""
    return {
        "Logistic regression": build_logistic(X),
        "Random Forest": build_random_forest(X),
        "XGBoost": build_xgboost(X, y),
        "CatBoost": build_catboost(X),
    }


def fit_all(models, X_train, y_train):
    for name, model in models.items():
        print(f"[fit] {name}")
        model.fit(X_train, y_train)
    return models
