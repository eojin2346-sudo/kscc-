"""평가, 변수 영향력, 과적합 확인, 보정(calibration).

원본 노트북 셀 [5] evaluate_model, [7] 로지스틱 OR, [8] 트리 중요도,
[9] 상관 히트맵, [14] learning curve, [15] Train/Test AUC, [17] calibration.
그림 함수는 save_path를 주면 파일로 저장하고, 없으면 화면에 띄운다.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             f1_score, roc_auc_score)
from sklearn.model_selection import learning_curve

from .config import THRESHOLD


def _finish(save_path):
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


# ======================================================================
# 성능
# ======================================================================
def evaluate_model(name, model, X_test, y_test, threshold=THRESHOLD):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    result = {
        "model": name,
        "roc_auc": roc_auc_score(y_test, proba),
        "f1": f1_score(y_test, pred),
        "accuracy": accuracy_score(y_test, pred),
        "brier": brier_score_loss(y_test, proba),
    }
    print(f"===== {name} =====")
    print(f"ROC-AUC: {result['roc_auc']:.4f}")
    print(f"F1-score: {result['f1']:.4f}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, pred, digits=3))
    return result


def evaluate_all(models, X_test, y_test):
    """여러 모델을 평가하고 결과 표(DataFrame)를 돌려준다."""
    rows = [evaluate_model(n, m, X_test, y_test) for n, m in models.items()]
    return pd.DataFrame(rows).set_index("model").round(4)


# ======================================================================
# 변수 영향력
# ======================================================================
def logistic_odds_ratios(log_pipe, top_n=10):
    """로지스틱 회귀계수 → 오즈비(OR). 표준화된 변수 기준."""
    names = log_pipe.named_steps["pre"].get_feature_names_out()
    coef = pd.Series(log_pipe.named_steps["log"].coef_[0], index=names)
    OR = np.exp(coef).sort_values(ascending=False)
    print(f"\n===== Logistic Regression OR (Top {top_n}) =====")
    print(OR.head(top_n).round(3))
    print(f"\n===== Logistic Regression OR (Bottom {top_n}) =====")
    print(OR.tail(top_n).round(3))
    return OR


def tree_feature_importance(models, top_n=10):
    """트리 모델 변수 중요도. {이름: Series} 를 돌려준다.

    주의: 모델마다 기준이 다르다.
      RF   - 불순도 감소(합 1)
      XGB  - 기본 gain 기반(합 1)
      Cat  - PredictionValuesChange(합 100)
    """
    out = {}
    for name, pipe in models.items():
        model = list(pipe.named_steps.values())[-1]
        names = pipe.named_steps["preprocessor"].get_feature_names_out()
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        else:
            imp = model.get_feature_importance()
        s = pd.Series(imp, index=names).sort_values(ascending=False)
        print(f"\n===== {name} Feature Importance (Top {top_n}) =====")
        print(s.head(top_n).round(4))
        print(f"\n===== {name} Feature Importance (Bottom 10) =====")
        print(s.tail(10).round(3))
        out[name] = s
    return out


def vif_table(X):
    """분산팽창지수(VIF). 수치형 변수만, 결측은 중앙값으로 채워 계산한다.

    VIF_j = 1 / (1 - R^2_j), R^2_j 는 변수 j를 나머지 변수로 회귀한 결정계수.
    """
    from sklearn.linear_model import LinearRegression
    num = X.select_dtypes("number")
    num = num.loc[:, num.nunique() > 1]
    num = num.fillna(num.median())
    out = {}
    for c in num.columns:
        others = num.drop(columns=c)
        r2 = LinearRegression().fit(others, num[c]).score(others, num[c])
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out, name="VIF").sort_values(ascending=False)


def plot_corr_heatmap(X, save_path=None):
    import seaborn as sns
    plt.figure(figsize=(12, 10))
    sns.heatmap(X.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    _finish(save_path)


# ======================================================================
# 과적합 확인
# ======================================================================
def plot_learning_curve(model, X_train, y_train, title=None, cv=3, scoring="roc_auc",
                        save_path=None):
    sizes, tr, va = learning_curve(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    plt.plot(sizes, tr.mean(axis=1), label="Train")
    plt.plot(sizes, va.mean(axis=1), label="Validation")
    plt.xlabel("Training set size")
    plt.ylabel(scoring)
    if title:
        plt.title(title)
    plt.legend()
    _finish(save_path)
    return sizes, tr, va


def train_test_auc(name, model, X_train, y_train, X_test, y_test):
    tr = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    te = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name} Train AUC: {tr:.4f}")
    print(f"{name} Test  AUC: {te:.4f}")
    return tr, te


# ======================================================================
# 신뢰성 (Brier score & calibration plot)
# ======================================================================
def calibrate(model, X_train, y_train, method="isotonic", cv=3):
    """확률 보정. 클래스 가중치로 부풀려진 확률을 실제 비율에 맞춘다.

    train 안에서 cv-fold로 모델을 다시 학습하고 보정기를 맞추므로
    test 데이터는 쓰지 않는다.
    """
    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV
    cal = CalibratedClassifierCV(clone(model), method=method, cv=cv)
    return cal.fit(X_train, y_train)


def calibration_analysis(name, model, X_test, y_test, n_bins=10, save_path=None):
    proba = model.predict_proba(X_test)[:, 1]
    brier = brier_score_loss(y_test, proba)
    print(f"\n=== {name} ===")
    print("Brier Score:", round(brier, 4))

    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=n_bins, strategy="uniform")
    plt.plot(prob_pred, prob_true, marker="o", label=name)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("Predicted probability")
    plt.ylabel("True probability")
    plt.title("Calibration Plot")
    plt.legend()
    _finish(save_path)
    return brier
