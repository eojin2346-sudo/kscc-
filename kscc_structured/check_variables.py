"""분석에 쓰는 KNHANES 변수의 설명·코드값·분포를 원자료에서 확인한다.

    python check_variables.py            # 2019~2023 각 연도
    python check_variables.py 2021       # 특정 연도만

.sav 파일에 들어 있는 변수 설명(라벨)과 값 라벨을 출력하고,
outputs/variable_check.csv 로 저장한다. 라벨 정의와 코드 처리(8/9 = 비해당·모름 등)가
맞는지 이 결과로 확인한다.
"""
import os
import sys

import pandas as pd
import pyreadstat

from kscc import config
from kscc.features import INCOME_COLS

VARIABLES = {
    "당뇨 라벨": ["HE_glu", "HE_HbA1c", *config.DM_DIAGNOSIS_COLS, *config.DM_TREATMENT_COLS,
                "HE_DM", "HE_DM_HbA1c", "HE_DMdg", "HE_DMdr", "HE_insulin",
                "DM1_dg", "DM2_dg", "DM3_dg", "DM4_dg", "DM8_dg"],
    "인구·사회": ["sex", "age", "educ", *INCOME_COLS],
    "흡연": ["BS1_1", "BS3_1", "BS2_1", "BS3_2", "BS6_2_1", "BS6_2_2", "BS6_3"],
    "음주·수면": ["BD1_11", "BD2_1", "BP16_1", "BP16_2"],
    "신체·혈압": ["HE_BMI", "HE_ht", "HE_wt", "HE_wc", "HE_sbp", "HE_dbp", "HE_SBP", "HE_DBP",
                "DI1_2", "HE_HP"],
    "혈액·소변": ["HE_chol", "HE_TG", "HE_WBC", "HE_HB", "HE_crea", "HE_Uglu"],
    "동반질환": ["DI2_dg", "DL1_dg", "HE_HCHOL", "HE_HTG",
               "HE_IHDfh1", "HE_IHDfh2", "HE_IHDfh3", "HE_STRfh1", "HE_STRfh2", "HE_STRfh3"],
}


def check_year(year):
    path = os.path.join(config.DATA_DIR, f"HN{str(year)[-2:]}_ALL.sav")
    if not os.path.exists(path):
        print(f"[WARN] 파일 없음: {path}")
        return []
    df, meta = pyreadstat.read_sav(path)
    labels = meta.column_names_to_labels
    value_labels = meta.variable_value_labels

    rows = []
    print(f"\n################ {year} ################")
    for group, cols in VARIABLES.items():
        print(f"\n== {group} ==")
        for c in cols:
            if c not in df.columns:
                print(f"  {c:12s} (없음)")
                rows.append({"year": year, "group": group, "variable": c, "exists": False})
                continue
            s = df[c]
            vl = value_labels.get(c, {})
            n_unique = s.nunique()
            print(f"  {c:12s} {labels.get(c, '')}")
            if vl:
                print(f"               값 라벨: {vl}")
            if n_unique <= 15:
                print(f"               분포: {s.value_counts(dropna=False).sort_index().to_dict()}")
            else:
                print(f"               범위: {s.min()} ~ {s.max()}, 결측 {s.isna().sum()}")
            rows.append({"year": year, "group": group, "variable": c, "exists": True,
                         "label": labels.get(c, ""), "value_labels": str(vl),
                         "n_unique": n_unique, "n_missing": int(s.isna().sum())})
    return rows


def main():
    years = [int(a) for a in sys.argv[1:]] or list(config.MODEL_YEARS)
    rows = []
    for y in years:
        rows += check_year(y)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(config.OUTPUT_DIR / "variable_check.csv",
                              index=False, encoding="utf-8-sig")
    print(f"\n저장: {config.OUTPUT_DIR / 'variable_check.csv'}")


if __name__ == "__main__":
    main()
