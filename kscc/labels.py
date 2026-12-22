"""당뇨병 라벨 정의.

1 = 당뇨병, 0 = 정상 또는 전당뇨, NaN = 판정 불가 (분석에서 제외)

기준 (하나라도 해당하면 1) — 질병관리청 국민건강통계의 당뇨병 유병 정의와 같다:
  - 공복혈당 >= 126 mg/dL
  - HbA1c >= 6.5%
  - 의사진단 (DE1_dg == 1)
  - 치료 (인슐린 DE1_31 == 1 또는 경구혈당강하제 DE1_32 == 1)

주의:
  - DM1_dg~DM8_dg 는 이름과 달리 근골격계 질환(골관절염 등) 문항이라 쓰지 않는다.
  - HE_DM 은 1 = 정상, 2 = 공복혈당장애, 3 = 당뇨병인 유병 분류 변수라서
    진단 여부(== 1)로 쓰면 안 된다.
  - 혈액검사가 없고 진단 응답도 없는 사람은 0이 아니라 NaN으로 두고 제외한다.
"""
import pandas as pd

from .config import (DM_DIAGNOSIS_COLS, DM_TREATMENT_COLS, FASTING_GLUCOSE_CUT, HBA1C_CUT,
                     TARGET_COL)


def _any_eq1(df, cols):
    """cols 중 하나라도 1이면 True. 응답 근거가 하나도 없으면(전부 결측/8/9) NaN."""
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.Series(pd.NA, index=df.index, dtype="boolean")
    v = df[cols].apply(pd.to_numeric, errors="coerce")
    answered = v.notna() & ~v.isin([8, 9])
    hit = v.eq(1).any(axis=1)
    return hit.astype("boolean").mask(~answered.any(axis=1) & ~hit)


def classify_diabetes(df):
    glucose = pd.to_numeric(df.get("glucose"), errors="coerce")
    hba1c = (pd.to_numeric(df["HE_HbA1c"], errors="coerce")
             if "HE_HbA1c" in df.columns else pd.Series(float("nan"), index=df.index))

    lab_pos = (glucose >= FASTING_GLUCOSE_CUT) | (hba1c >= HBA1C_CUT)
    lab_known = glucose.notna() | hba1c.notna()

    diagnosed = _any_eq1(df, DM_DIAGNOSIS_COLS)
    treated = _any_eq1(df, DM_TREATMENT_COLS)

    positive = lab_pos | diagnosed.fillna(False) | treated.fillna(False)
    # 음성으로 판정하려면 최소한 검사 수치나 진단 문항 응답이 있어야 한다.
    known = lab_known | diagnosed.notna()

    y = pd.Series(pd.NA, index=df.index, dtype="Int64")
    y[positive] = 1
    y[~positive & known] = 0
    return y


def add_label(df):
    df = df.copy()
    df[TARGET_COL] = classify_diabetes(df)
    n0 = len(df)
    df = df.dropna(subset=[TARGET_COL])
    if len(df) < n0:
        print(f"[label] 판정 불가로 제외: {n0 - len(df)}명")
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df
