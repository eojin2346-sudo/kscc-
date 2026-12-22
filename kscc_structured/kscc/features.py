"""파생변수 생성.

KNHANES 설문 응답의 특수 코드(8/88/888 = 비해당, 9/99/999 = 모름·무응답)는
결측으로 처리한다. 변수별 코드값은 check_variables.py 로 원자료 라벨을 확인할 것.
"""
import numpy as np
import pandas as pd


# ======================================================================
# 공통 도우미
# ======================================================================
def _num(r, col, missing=()):
    """행 r에서 col 값을 숫자로 꺼낸다. 없거나 missing 코드면 NaN."""
    v = pd.to_numeric(r.get(col), errors="coerce")
    if pd.isna(v) or v in missing:
        return np.nan
    return float(v)


def _col(df, *names):
    """존재하는 첫 컬럼을 숫자 Series로. 하나도 없으면 전부 NaN."""
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce")
    return pd.Series(np.nan, index=df.index)


# ======================================================================
# 생활습관
# ======================================================================
def calc_sleep(r):
    """평균 수면시간 = (주중*5 + 주말*2) / 7. 88, 99는 결측."""
    wk = _num(r, "BP16_1", missing=(88, 99))
    we = _num(r, "BP16_2", missing=(88, 99))
    return (wk * 5 + we * 2) / 7     # 둘 중 하나라도 NaN이면 NaN


# BD1_11 (최근 1년 음주 빈도) → 주당 음주 횟수
#   1 최근 1년간 전혀 안 마심, 2 월 1회 미만, 3 월 1회, 4 월 2~4회,
#   5 주 2~3회, 6 주 4회 이상, 8 비해당(평생 비음주), 9 모름
ALC_FREQ_PER_WEEK = {1: 0, 2: 0.06, 3: 0.25, 4: 0.75, 5: 2.5, 6: 5.5, 8: 0}
# BD2_1 (1회 음주량) → 잔: 1 1~2잔, 2 3~4잔, 3 5~6잔, 4 7~9잔, 5 10잔 이상
ALC_CUPS = {1: 1.5, 2: 3.5, 3: 5.5, 4: 8, 5: 10}


def calc_alc(r):
    """주당 알코올 섭취량(g) = 주당 음주 횟수 * 1회 음주량(잔) * 10g.

    원본과 달리 '모름(9)'은 0이 아니라 결측으로 처리한다.
    """
    f = _num(r, "BD1_11")
    if np.isnan(f) or f not in ALC_FREQ_PER_WEEK:
        return np.nan
    freq = ALC_FREQ_PER_WEEK[f]
    if freq == 0:
        return 0.0
    c = _num(r, "BD2_1")
    if np.isnan(c) or c not in ALC_CUPS:
        return np.nan
    return freq * ALC_CUPS[c] * 10


def compute_smoking_status(row):
    """흡연 상태: current / former / never.

    BS3_1: 1 매일, 2 가끔, 3 과거 흡연, 8 비해당
    BS1_1: 1 5갑 미만, 2 5갑 이상, 3 피운 적 없음
    평생 5갑(100개비) 미만도 비흡연자로 보는 것이 표준 정의라서
    원본(BS1_1 == 3만 never)과 달리 BS1_1 == 1도 never로 둔다.
    """
    bs3 = _num(row, "BS3_1")
    bs1 = _num(row, "BS1_1")
    if bs3 in (1, 2):
        return "current"
    if bs3 == 3:
        return "former"
    if bs1 in (1, 3):
        return "never"
    return np.nan


SMOKE_MISSING = (888, 999)


def compute_pack_years(row):
    """갑년(pack-years). 'smoking' 컬럼이 먼저 있어야 한다."""
    s = row["smoking"]
    if s == "never":
        return 0.0
    if s == "current":
        start = _num(row, "BS2_1", SMOKE_MISSING)     # 흡연 시작 연령
        per_day = _num(row, "BS3_2", SMOKE_MISSING)   # 하루 흡연량(개비)
        age = _num(row, "age")
        years = age - start
        if np.isnan(years) or years < 0:
            return np.nan
        return per_day / 20 * years
    if s == "former":
        per_day = _num(row, "BS6_3", SMOKE_MISSING)   # 금연 전 하루 흡연량
        yrs = _num(row, "BS6_2_1", SMOKE_MISSING)     # 흡연 기간(년)
        if np.isnan(yrs):
            months = _num(row, "BS6_2_2", SMOKE_MISSING)
            yrs = months / 12
        return per_day / 20 * yrs
    return np.nan


# ======================================================================
# 신체계측 / 사회경제
# ======================================================================
def calc_bmi(r):
    """BMI: HE_BMI → 없으면 키·몸무게로 계산 → 그래도 없으면 NaN."""
    bmi = _num(r, "HE_BMI")
    if np.isnan(bmi):
        h = _num(r, "HE_ht")
        w = _num(r, "HE_wt")
        if h > 0 and not np.isnan(w):
            bmi = w / (h / 100) ** 2
    return bmi


def bmi_to_cat(bmi):
    """BMI 범주: 1(<23), 2(23~25), 3(>=25). 결측은 NaN 그대로.

    원본은 HE_BMI가 NaN일 때 비교가 모두 False가 되어 3(비만)으로 분류됐다.
    남은 결측은 파이프라인에서 처리한다 (로지스틱: train 중앙값, 트리: 모델이 직접).
    """
    if np.isnan(bmi):
        return np.nan
    if bmi < 23:
        return 1.0
    if bmi < 25:
        return 2.0
    return 3.0


def create_edu(r):
    """교육 수준 1~4. 8, 88, 99는 결측.

    NOTE: 원본 매핑({3:1, 4:2, 5:3}, 나머지 4)을 유지했다. educ 코드에 1, 2가
    있다면 4(최고 학력)로 들어가므로 check_variables.py 로 코드값을 꼭 확인할 것.
    """
    edu = _num(r, "educ")
    if np.isnan(edu) or edu in (8, 88, 99):
        return np.nan
    return float({3: 1, 4: 2, 5: 3}.get(int(edu), 4))


INCOME_COLS = ["incm", "ho_incm", "incm5", "ho_incm5", "incm_qurt", "HINC_Q", "INCOME"]


def calc_inc(r):
    """소득 4분위 (1~4). 존재하는 첫 소득 컬럼을 사용."""
    src = next((c for c in INCOME_COLS if c in r.index), None)
    if src is None:
        return np.nan
    inc = _num(r, src)
    return inc if inc in (1, 2, 3, 4) else np.nan


# ======================================================================
# 동반질환 (DataFrame 단위)
# ======================================================================
def calc_dyslip(df):
    """이상지질혈증 (이진). 의사진단 변수가 있으면 그것, 없으면 검사 기준."""
    for c in ("DI2_dg", "DL1_dg"):          # DI2_dg: 이상지질혈증 의사진단
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            return (v == 1).astype("Int64").mask(v.isna() | v.isin([8, 9]))
    has = (_col(df, "HE_HCHOL") == 1) | (_col(df, "HE_HTG") == 1)
    return has.astype("Int64")


def calc_hypertension(df):
    """고혈압 (이진): SBP>=140 또는 DBP>=90 또는 혈압약 복용 또는 HE_HP==4.

    - 혈압 컬럼은 HE_sbp/HE_dbp(소문자)와 대문자 표기를 모두 찾는다.
      원본은 대문자만 찾아서 컬럼이 없으면 혈압 기준이 빠졌다.
    - DI1_2(혈압조절제 복용): 1~4 = 복용, 5 = 미복용. 원본은 5까지 복용으로 셌다.
    """
    sbp = _col(df, "HE_sbp", "HE_SBP")
    dbp = _col(df, "HE_dbp", "HE_DBP")
    med = _col(df, "DI1_2")
    he_hp = _col(df, "HE_HP")
    return ((sbp >= 140) | (dbp >= 90) | med.isin([1, 2, 3, 4]) | (he_hp == 4)).astype(int)


def calc_cvd(row):
    """심혈관질환 가족력 (허혈성심장질환 + 뇌졸중; 부·모·형제자매)."""
    ihd = any(row.get(c) == 1 for c in ["HE_IHDfh1", "HE_IHDfh2", "HE_IHDfh3"] if c in row)
    stroke = any(row.get(c) == 1 for c in ["HE_STRfh1", "HE_STRfh2", "HE_STRfh3"] if c in row)
    return int(ihd or stroke)


# ======================================================================
# 일괄 적용
# ======================================================================
LAB_COLUMN_MAP = {
    "glucose": ("HE_glu",),          # 공복혈당 (라벨 계산용, 입력 변수 아님)
    "waist": ("HE_wc",),
    "sbp": ("HE_sbp", "HE_SBP"),
    "dbp": ("HE_dbp", "HE_DBP"),
    "chol": ("HE_chol",),
    "tg": ("HE_TG",),                # 중성지방
    "wbc": ("HE_WBC",),              # 백혈구수
    "hb": ("HE_HB",),                # 헤모글로빈
    "crea": ("HE_crea",),
    "glycosuria": ("HE_Uglu",),      # 요당 (원본은 숫자 변환 없이 사용)
}


def add_derived_features(df):
    """생활습관·사회경제·동반질환 파생변수를 추가한다."""
    df = df.copy()
    df["smoking"] = df.apply(compute_smoking_status, axis=1)
    df["pack_years"] = df.apply(compute_pack_years, axis=1)
    df["sleep_hours"] = df.apply(calc_sleep, axis=1)
    df["alcohol_g_per_week"] = df.apply(calc_alc, axis=1)
    df["bmi"] = df.apply(calc_bmi, axis=1)
    df["bmi_cat"] = df["bmi"].map(bmi_to_cat)
    df["education"] = df.apply(create_edu, axis=1)
    df["income"] = df.apply(calc_inc, axis=1)
    df["dyslip"] = calc_dyslip(df).astype("float")
    df["hypertension"] = calc_hypertension(df)
    df["cvd"] = df.apply(calc_cvd, axis=1)
    return df


def add_lab_features(df):
    """검진 수치를 분석용 이름으로 복사한다 (숫자 변환)."""
    df = df.copy()
    for new, srcs in LAB_COLUMN_MAP.items():
        df[new] = _col(df, *srcs)
    return df
