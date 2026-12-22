"""기간별(2013~2018 vs 2019~2023) 변수 분포 차이 검정 (원본 전처리.py).

원본과 달라진 점:
  - 범주형 판단: KNHANES는 범주형도 숫자 코드로 저장돼 있어 원본은 거의 모든
    변수를 t-test로 처리했다. 여기서는 서로 다른 값이 max_levels 개 이하이면
    범주형으로 보고 카이제곱 검정을 한다.
  - 카이제곱 교차표: 원본은 crosstab(그룹1 값, 그룹2 값)이라 인덱스가 겹치지 않아
    의미 없는 표였다. 여기서는 crosstab(값, 기간)으로 만든다.
  - 수백 개 변수를 한꺼번에 검정하므로 Benjamini-Hochberg FDR 보정값(q-value)을 함께 낸다.
  - 설문 특수 코드(8/9, 88/99, 888/999 등)는 변수마다 의미가 달라 자동으로 지우지 않는다.
    해석할 변수는 check_variables.py 로 코드값을 확인할 것.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

from .config import PERIOD_1, PERIOD_2


def bh_fdr(p):
    """Benjamini-Hochberg 보정 q-value (NaN은 그대로)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def compare_periods(df, year_col="year", period_1=PERIOD_1, period_2=PERIOD_2,
                    max_levels=10):
    in1 = df[year_col].between(*period_1)
    in2 = df[year_col].between(*period_2)
    sub = df[in1 | in2]
    period = np.where(in2[in1 | in2], "P2", "P1")

    results = []
    for col in df.columns:
        if col == year_col:
            continue
        a = sub.loc[period == "P1", col].dropna()
        b = sub.loc[period == "P2", col].dropna()
        if a.empty or b.empty:
            continue

        numeric = pd.api.types.is_numeric_dtype(sub[col])
        n_levels = sub[col].nunique(dropna=True)

        if numeric and n_levels > max_levels:
            stat, p = ttest_ind(a, b, equal_var=False)
            test = "Welch t-test"
        else:
            table = pd.crosstab(sub[col], period)
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            try:
                stat, p, _, _ = chi2_contingency(table)
            except ValueError:
                stat, p = np.nan, np.nan
            test = "Chi-square"

        results.append({"Variable": col, "Test": test, "Levels": n_levels,
                        "Mean_P1": a.mean() if numeric else np.nan,
                        "Mean_P2": b.mean() if numeric else np.nan,
                        "Statistic": stat, "p-value": p})

    res = pd.DataFrame(results)
    if not res.empty:
        res["q-value (BH)"] = bh_fdr(res["p-value"])
    return res


def significant(result_df, alpha=0.05, use_fdr=True):
    col = "q-value (BH)" if use_fdr else "p-value"
    return result_df[result_df[col] < alpha]
