"""프로젝트 전체에서 쓰는 경로, 기간, 변수 목록, 실험 설정."""
from pathlib import Path

# ----------------------------------------------------------------------
# 경로
# ----------------------------------------------------------------------
# 국민건강영양조사 원시자료 (HN13_ALL.sav ~ HN23_ALL.sav)
DATA_DIR = Path(r"C:\Users\knw19\OneDrive\바탕 화면\HN13-23")
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# ----------------------------------------------------------------------
# 대상
# ----------------------------------------------------------------------
MODEL_YEARS = range(2019, 2024)           # 모델링 대상: 2019~2023
MIN_AGE = 19                              # 성인만 (소아는 혈액검사·진단 문항이 대부분 비해당)

PERIOD_TEST_YEARS = range(2013, 2024)     # 기간 비교 검정 대상: 2013~2023
PERIOD_1 = (2013, 2018)
PERIOD_2 = (2019, 2023)

# ----------------------------------------------------------------------
# 변수
# ----------------------------------------------------------------------
# glucose(공복혈당)는 라벨 정의(>=126)에 쓰이므로 입력에서 뺐다 (라벨 누수 방지).
FEATURE_COLS = [
    "age", "income", "education", "pack_years", "alcohol_g_per_week",
    "waist", "sbp", "dbp", "chol", "tg", "wbc", "hb", "crea",
    "dyslip", "sleep_hours", "bmi_cat", "cvd", "hypertension",
    "glycosuria",
]
TARGET_COL = "diabetes_label"

CAT_COLS = ["income", "education"]                    # 명목형 → 원-핫
LOG_COLS = ["alcohol_g_per_week", "chol", "wbc"]      # 로지스틱에서 log1p 변환

# ----------------------------------------------------------------------
# 당뇨 라벨에 쓰는 KNHANES 변수 (코드값은 check_variables.py 로 원자료에서 확인)
# ----------------------------------------------------------------------
DM_DIAGNOSIS_COLS = ["DE1_dg"]            # 당뇨병 의사진단 (1 = 있음)
DM_TREATMENT_COLS = ["DE1_31", "DE1_32"]  # 인슐린, 경구혈당강하제 (1 = 치료)
FASTING_GLUCOSE_CUT = 126
HBA1C_CUT = 6.5

# ----------------------------------------------------------------------
# 실험 설정
# ----------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.3          # 7:3 층화 분할
CV_SPLITS = 3            # 튜닝용 StratifiedKFold
N_ITER = 20              # RandomizedSearchCV 탐색 횟수
SCORING = "roc_auc"
THRESHOLD = 0.5          # 분류 임계값
