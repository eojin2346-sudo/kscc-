# 국민건강영양조사 기반 남성 당뇨병 위험 예측

2019~2023년 국민건강영양조사(KNHANES) 원시자료로 성인 남성의 당뇨병 여부를 예측하는 분석 코드입니다.
로지스틱 회귀로 위험요인을 해석하고, Random Forest·XGBoost·CatBoost로 예측 성능을 비교합니다.

> 실제 KNHANES 원자료로 돌린 결과는 아직 이 문서에 없습니다.
> 원자료가 있는 PC에서 먼저 `python check_variables.py`로 변수 코드를 확인하세요 (4장).

---

## 1. 데이터와 라벨

| 항목 | 내용 |
|---|---|
| 출처 | 국민건강영양조사 원시자료 `HN19_ALL.sav` ~ `HN23_ALL.sav` |
| 대상 | 2019~2023년, 19세 이상 남성 |
| 분할 | train 70% / test 30%, 층화 분할, random_state=42 |

**당뇨병 라벨** (질병관리청 국민건강통계의 당뇨병 유병 정의). 하나라도 해당하면 1, 아니면 0입니다.
- 공복혈당 ≥ 126 mg/dL
- HbA1c ≥ 6.5%
- 의사진단 (`DE1_dg == 1`)
- 치료 (인슐린 `DE1_31 == 1` 또는 경구혈당강하제 `DE1_32 == 1`)

혈액검사 수치도 진단 응답도 없어서 판정할 수 없는 사람은 제외합니다.
`DM1_dg`~`DM8_dg`는 이름과 달리 근골격계 질환 문항이고, `HE_DM`은 1 = 정상인 분류 변수라서 라벨에 쓰지 않습니다.

---

## 2. 입력 변수 (19개)

| 구분 | 변수 | 만드는 방법 |
|---|---|---|
| 인구·사회 | age, income, education | 소득 4분위(1~4), 교육 1~4 |
| 흡연 | pack_years | 하루 개비 ÷ 20 × 흡연 연수. 평생 5갑(100개비) 미만은 비흡연자(0) |
| 음주 | alcohol_g_per_week | 주당 음주 횟수 × 1회 잔 수 × 10g. 비해당(평생 비음주)은 0, 모름은 결측 |
| 수면 | sleep_hours | (주중 × 5 + 주말 × 2) ÷ 7 |
| 신체계측 | waist, bmi_cat | BMI < 23 / 23~25 / ≥ 25 → 1 / 2 / 3 |
| 혈압 | sbp, dbp, hypertension | 고혈압 = SBP ≥ 140 또는 DBP ≥ 90 또는 혈압약 복용(DI1_2 = 1~4) 또는 HE_HP = 4 |
| 혈액 | chol, tg, wbc, hb, crea | 검진 수치 |
| 소변 | glycosuria | `HE_Uglu` |
| 동반질환 | dyslip, cvd | 이상지질혈증 진단(`DI2_dg`), 심혈관질환 가족력 |

**공복혈당(glucose)은 입력에서 뺐습니다.** 라벨 정의(≥ 126)에 직접 쓰이므로, 넣으면 모델이 정답 규칙을 그대로 보게 됩니다(라벨 누수).
요당(glycosuria)도 고혈당의 결과 지표라 누수 성격이 일부 있습니다. 넣은 모델과 뺀 모델을 함께 보고하는 것을 권합니다.

설문 특수 코드(8/88/888 = 비해당, 9/99/999 = 모름·무응답)는 결측으로 처리합니다.

### BMI 결측 처리
1. `HE_BMI`가 비어 있으면 키(`HE_ht`)·몸무게(`HE_wt`)로 다시 계산합니다.
2. 그래도 없으면 결측으로 둡니다.
   - 로지스틱: 파이프라인의 `SimpleImputer`가 train 중앙값으로 채웁니다 (test 정보가 새지 않음).
   - 트리 모델: XGBoost·CatBoost·RF가 NaN을 직접 처리합니다.

평균(가중평균 포함)으로 채우지 않는 이유는 `bmi_cat`이 범주형(1/2/3)이라 평균값에 의미가 없고, 조사 가중치 평균은 모집단 추정용이지 개인 결측을 채우는 방법이 아니기 때문입니다.
결측률은 `outputs/missing_rate.csv`에 저장됩니다.

---

## 3. 모델링

### 전처리
| | 로지스틱 회귀 | 트리 모델 (RF·XGBoost·CatBoost) |
|---|---|---|
| 결측 | 중앙값 / 최빈값 대치 | 대치 안 함 (모델이 처리) |
| 로그 변환 | alcohol, chol, wbc → `log1p` | 없음 |
| 스케일링 | StandardScaler | 없음 |
| 범주형 | income, education 원-핫 (drop first) | 같음 |

### 모델 (베이스라인)
| 모델 | 설정 | 클래스 가중치 |
|---|---|---|
| Logistic | L2, saga, max_iter 1000 | `class_weight='balanced'` |
| Random Forest | 트리 500개 | `class_weight='balanced'` |
| XGBoost | 500 rounds, lr 0.05, depth 4 | `scale_pos_weight = 음성 수 ÷ 양성 수` |
| CatBoost | 200 iterations, lr 0.05, depth 4 | `auto_class_weights='Balanced'` |

### 튜닝
`RandomizedSearchCV` 20회, 3-fold 층화 CV, ROC-AUC 기준.

| 모델 | 탐색 범위 |
|---|---|
| XGBoost | learning_rate 0.03~0.23, max_depth 3~7, n_estimators 100~249, subsample·colsample_bytree 0.7~1.0 |
| CatBoost | depth 4~7, learning_rate 0.03~0.23, iterations 200~599, l2_leaf_reg 2~10, bagging_temperature 0~2 |
| Logistic | C 0.01~1 (log-uniform) |
| Random Forest | n_estimators 100~199, max_depth 5~14, min_samples_split 2~7, min_samples_leaf 1~3, max_features sqrt/log2 |

### 평가
| 단계 | 내용 |
|---|---|
| 성능 | test에서 ROC-AUC, F1, Accuracy, Brier (임계값 0.5) |
| 해석 | 로지스틱 오즈비, 트리 feature importance, 상관 히트맵, VIF |
| 과적합 | XGBoost·CatBoost learning curve, Train/Test AUC |
| 신뢰성 | 보정 전후 calibration plot과 Brier score (isotonic, train 안에서 3-fold) |

클래스 가중치를 주면 예측 확률이 실제 유병률보다 높게 나옵니다. 확률을 그대로 쓰는 분석(보정 곡선, 리스크 점수)에는 보정한 확률(`evaluation.calibrate`)을 쓰세요. AUC는 순위만 보므로 가중치의 영향을 거의 받지 않습니다.

### 기간별 분포 비교 (`run_period_test.py`)
2013~2018년과 2019~2023년의 변수 분포를 비교합니다. 값 종류가 10개 이하이면 카이제곱(값 × 기간 교차표), 그보다 많으면 Welch t-test를 쓰고, 다중검정을 고려해 Benjamini-Hochberg FDR 보정 q < 0.05로 유의성을 판정합니다.

---

## 4. 원자료로 꼭 확인할 것

변수 코드값은 일반적인 KNHANES 정의에 맞춰 작성했습니다. 원자료가 있는 PC에서 아래를 실행하면 .sav 파일의 변수 설명과 값 라벨이 출력되고 `outputs/variable_check.csv`로 저장됩니다.

```powershell
python check_variables.py
```

| 변수 | 확인할 것 |
|---|---|
| `DE1_dg`, `DE1_31`, `DE1_32` | 당뇨 의사진단·인슐린·경구약 문항이 맞는지, 1 = 있음인지 |
| `DM1_dg` ~ `DM8_dg` | 당뇨와 무관한 문항인지 |
| `educ` | 코드값. 1, 2가 있다면 현재 매핑(나머지 → 4)에서 최고 학력으로 들어갑니다 |
| `DI1_2` | 5가 "미복용"인지 |
| `BS3_2`, `BS2_1`, `BS6_3` | 비해당·모름 코드가 888/999인지 |
| `HE_Uglu` | 요당 코드 순서 (음성 → 강양성) |
| `HE_sbp` / `HE_SBP` | 실제 컬럼명 |

---

## 5. 코드 구조

```
.
├── README.md
├── requirements.txt
├── check_variables.py      ← 원자료 변수 설명·코드값 확인
├── run_train.py            ← 모델 학습 전체 실행
├── run_period_test.py      ← 기간별 분포 비교
└── kscc/
    ├── config.py           경로, 대상(남성·19세 이상), 변수 목록, 라벨 변수, 실험 설정
    ├── data.py             .sav 불러오기, 대상 필터
    ├── features.py         파생변수 (특수 코드 결측 처리 포함)
    ├── labels.py           당뇨병 라벨 (판정 불가 제외)
    ├── preprocessing.py    X/y 분리, 층화 분할, 로지스틱용·트리용 전처리기
    ├── models.py           베이스라인 4개 모델 (모두 클래스 가중치)
    ├── tuning.py           탐색 범위, RandomizedSearchCV
    ├── evaluation.py       성능, 오즈비, 중요도, VIF, 히트맵, learning curve, 보정
    └── period_test.py      t-test / 카이제곱 + FDR 보정
```

---

## 6. 실행

```powershell
pip install -r requirements.txt
python check_variables.py
python run_train.py
python run_period_test.py
```

데이터 경로는 `kscc/config.py`의 `DATA_DIR`에서 바꿉니다. `python run_train.py --skip-tuning`은 베이스라인까지만 실행합니다.

### `outputs/`에 생기는 파일
| 파일 | 내용 |
|---|---|
| `missing_rate.csv` | 변수별 결측률 |
| `vif.csv` | 다중공선성 |
| `baseline_results.csv`, `tuned_results.csv` | AUC, F1, Accuracy, Brier |
| `logistic_odds_ratios.csv`, `importance_*.csv` | 변수 영향력 |
| `overfit_check.csv`, `learning_curve_*.png` | XGBoost·CatBoost 과적합 확인 |
| `brier_scores.csv`, `calibration_*_raw.png`, `calibration_*_isotonic.png` | 보정 전후 |
| `variable_check.csv` | 원자료 변수 설명·코드값 |
| `all_variables_test_results.csv`, `significant_variables.csv` | 기간별 분포 비교 |
