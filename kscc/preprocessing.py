"""모델 입력 전처리 (ColumnTransformer).

- 로지스틱 회귀: 결측 대치 + log1p + 표준화 + 원-핫
- 트리 모델:    수치형 그대로(passthrough) + 원-핫 (결측은 모델이 처리)
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CAT_COLS, FEATURE_COLS, LOG_COLS, RANDOM_STATE, TARGET_COL, TEST_SIZE


def make_xy(df, feature_cols=FEATURE_COLS):
    X = df[feature_cols]
    y = df[TARGET_COL].astype(int)
    return X, y


def split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """층화 7:3 분할. 반환: X_train, X_test, y_train, y_test."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def column_groups(X):
    """(num_cols, log_cols, cat_cols) 를 돌려준다."""
    cat_cols = [c for c in CAT_COLS if c in X.columns]
    log_cols = [c for c in LOG_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in log_cols + cat_cols]
    return num_cols, log_cols, cat_cols


def safe_log1p(a):
    a = np.asarray(a, dtype=float)
    a[a < 0] = np.nan
    return np.log1p(a)


def build_logistic_preprocessor(X):
    num_cols, log_cols, cat_cols = column_groups(X)
    return ColumnTransformer(
        transformers=[
            ("log", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
                ("sc", StandardScaler()),
            ]), log_cols),
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
            ]), cat_cols),
        ],
        remainder="drop",
    )


def build_tree_preprocessor(X):
    """트리 모델용 전처리기.

    LOG_COLS(alcohol_g_per_week, chol, wbc)도 변환 없이 넣는다. 트리는 단조
    변환이 필요 없기 때문이다. (num_cols 에는 이 세 변수가 빠져 있으므로
    log_cols 를 따로 더해야 한다. 빼먹으면 remainder='drop' 으로 사라진다.)
    결측은 대치하지 않는다 (RF·XGBoost·CatBoost 모두 NaN을 직접 처리).
    """
    num_cols, log_cols, cat_cols = column_groups(X)
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", log_cols + num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )
