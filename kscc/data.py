"""국민건강영양조사(KNHANES) .sav 원시자료 불러오기."""
import os

import pandas as pd
import pyreadstat

from .config import DATA_DIR, MIN_AGE


def load_knhanes(years, data_dir=DATA_DIR, year_col="YEAR", skip_missing=True):
    """연도별 HNyy_ALL.sav 파일을 읽어 하나의 DataFrame으로 합친다.

    years:        불러올 연도 (예: range(2019, 2024))
    year_col:     연도를 기록할 컬럼명
    skip_missing: True면 없는 파일은 경고만 하고 건너뜀
    """
    dfs = []
    for y in years:
        path = os.path.join(data_dir, f"HN{str(y)[-2:]}_ALL.sav")
        if not os.path.exists(path):
            if skip_missing:
                print(f"[WARN] 파일 없음: {path}")
                continue
            raise FileNotFoundError(path)
        df_y, _meta = pyreadstat.read_sav(path)
        df_y[year_col] = y
        dfs.append(df_y)

    if not dfs:
        raise RuntimeError("읽을 파일이 없습니다.")
    return pd.concat(dfs, ignore_index=True)


def filter_population(df, min_age=MIN_AGE):
    """분석 대상: 남성(sex == 1), min_age세 이상.

    원본은 나이 제한이 없어 소아·청소년까지 포함됐다. 소아는 혈액검사와
    당뇨 진단 문항이 대부분 '비해당'이라 라벨이 0으로 채워진다.
    """
    age = pd.to_numeric(df["age"], errors="coerce")
    mask = (df["sex"] == 1)
    if min_age is not None:
        mask &= age >= min_age
    return df[mask].copy()
