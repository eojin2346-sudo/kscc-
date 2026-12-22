"""하이퍼파라미터 튜닝 (원본 노트북 셀 [12]).

RandomizedSearchCV, 3-fold 층화 CV, ROC-AUC 기준, 모델별 20회 탐색.
"""
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .config import CV_SPLITS, N_ITER, RANDOM_STATE, SCORING
from .models import LOGISTIC_HAS_PENALTY

# scipy uniform(loc, scale) 은 [loc, loc + scale] 구간이다.
SEARCH_SPACES = {
    "Logistic regression": {
        "log__C": loguniform(1e-2, 1),            # 0.01 ~ 1
        # L2 고정 (원본: 'log__penalty': ['l2'])
        **({"log__penalty": ["l2"]} if LOGISTIC_HAS_PENALTY else {"log__l1_ratio": [0.0]}),
    },
    "Random Forest": {
        "rf__n_estimators": randint(100, 200),
        "rf__max_depth": randint(5, 15),
        "rf__min_samples_split": randint(2, 8),
        "rf__min_samples_leaf": randint(1, 4),
        "rf__max_features": ["sqrt", "log2"],
    },
    "XGBoost": {
        "xgb__learning_rate": uniform(0.03, 0.2),       # 0.03 ~ 0.23
        "xgb__max_depth": randint(3, 8),                # 3 ~ 7
        "xgb__n_estimators": randint(100, 250),         # 100 ~ 249
        "xgb__subsample": uniform(0.7, 0.3),            # 0.7 ~ 1.0
        "xgb__colsample_bytree": uniform(0.7, 0.3),     # 0.7 ~ 1.0
    },
    "CatBoost": {
        "cat__depth": randint(4, 8),                    # 4 ~ 7
        "cat__learning_rate": uniform(0.03, 0.2),       # 0.03 ~ 0.23
        "cat__iterations": randint(200, 600),           # 200 ~ 599
        "cat__l2_leaf_reg": uniform(2, 8),              # 2 ~ 10 (L2 규제)
        "cat__bagging_temperature": uniform(0, 2),      # 0 ~ 2 (배깅 다양성)
    },
}


def make_cv(n_splits=CV_SPLITS, random_state=RANDOM_STATE):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def tune_models(models, X_train, y_train, n_iter=N_ITER, scoring=SCORING):
    """각 모델을 RandomizedSearchCV로 튜닝하고 (best 모델 dict, search 객체 dict)를 돌려준다."""
    cv = make_cv()
    best, searches = {}, {}
    for name, pipe in models.items():
        space = SEARCH_SPACES[name]
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring=scoring,
                                    cv=cv, n_jobs=-1, random_state=RANDOM_STATE)
        print(f"[tune] {name}")
        search.fit(X_train, y_train)
        print(f"       best CV {scoring}: {search.best_score_:.4f}")
        print(f"       best params: {search.best_params_}")
        best[f"{name} (tuned)"] = search.best_estimator_
        searches[name] = search
    return best, searches
