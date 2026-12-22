# 남성 당뇨병 위험 예측: 학습 방식 요약, 수정 내역, 코드 구조

원본: `eojin2346-sudo/kscc-` 레포의 `kscc.ipynb`(18셀)와 `전처리.py`.
이 폴더는 두 파일을 기능별 모듈로 나누고, 원본의 문제점을 고친 버전입니다.
**1장은 원본 기준 요약**, **2장이 수정 내역**입니다.

> 수정 후 코드는 가짜 데이터로만 검증했습니다. 실제 KNHANES 원자료로 돌린 결과는 아직 없습니다.
> 원자료가 있는 PC에서 먼저 `python check_variables.py`로 변수 코드를 확인하세요 (3장).

---

## 1. 원본의 학습 방식 요약

### 1-1. 데이터
| 항목 | 내용 |
|---|---|
| 출처 | 국민건강영양조사 원시자료 `HN19_ALL.sav` ~ `HN23_ALL.sav` |
| 대상 | 2019~2023년, 남성(sex == 1) 전체, 나이 제한 없음 |
| 표본 | 약 9,770명 (train 6,840 / test 2,931) |
| 양성 비율 | 약 24.6% |
| 분할 | 7:3 층화 분할, random_state=42 |

### 1-2. 모델과 학습 단계
| 단계 | 내용 |
|---|---|
| 베이스라인 | Logistic(L2, balanced), RF(500 trees, balanced), **XGBoost**(500 rounds, lr 0.05, depth 4), **CatBoost**(200 iter, lr 0.05, depth 4) |
| 튜닝 | `RandomizedSearchCV` 20회, 3-fold 층화 CV, ROC-AUC 기준 |
| XGBoost 탐색 범위 | learning_rate 0.03~0.23, max_depth 3~7, n_estimators 100~249, subsample·colsample 0.7~1.0 |
| CatBoost 탐색 범위 | depth 4~7, learning_rate 0.03~0.23, iterations 200~599, l2_leaf_reg 2~10, bagging_temperature 0~2 |
| 평가 | test에서 ROC-AUC, F1, Accuracy (임계값 0.5) |
| 해석 | 로지스틱 오즈비, 트리 feature importance, 상관 히트맵 |
| 과적합 | CatBoost learning curve, Train/Test AUC |
| 신뢰성 | Brier score, calibration plot |

### 1-3. 원본 결과 (노트북 출력)
| 모델 | 베이스라인 AUC | 튜닝 후 AUC | 튜닝 후 F1 | Brier | 당뇨 recall |
|---|---|---|---|---|---|
| Logistic | 0.8814 | 0.8826 | 0.7057 | 0.1054 | 0.769 |
| Random Forest | 0.8929 | 0.8922 | 0.7451 | 0.0800 | 0.658 |
| XGBoost | 0.8867 | 0.8959 | 0.7343 | 0.0526 | 0.591 |
| CatBoost | 0.8941 | 0.8892 | 0.7456 | 0.0528 | 0.619 |

CatBoost(tuned): Train AUC 0.9628 / Test AUC 0.8892.
**아래 수정 때문에 이 숫자들은 다시 계산해야 합니다.** 특히 glucose 제거와 라벨 수정으로 AUC가 꽤 내려갈 수 있습니다.

---

## 2. 수정 내역

| # | 문제 | 수정 | 파일 |
|---|---|---|---|
| 1 | **라벨 누수**: 라벨이 `glucose ≥ 126`인데 glucose가 입력 변수 | 입력 변수에서 glucose 제거 (20개 → 19개) | `config.py` |
| 2 | 트리 모델(RF·XGB·CatBoost)에 alcohol, chol, wbc가 들어가지 않음 | 트리 전처리기에 세 변수 포함 (변환 없이) | `preprocessing.py` |
| 3 | BMI 결측이 비만(3)으로 분류됨 | 아래 "BMI 결측 처리" 참고 | `features.py` |
| 4 | 부스팅 모델에 클래스 가중치 없음 | XGBoost `scale_pos_weight = 음성/양성`, CatBoost `auto_class_weights='Balanced'` | `models.py` |
| 5 | **라벨의 진단 변수 오류**: `DM1_dg`~`DM8_dg`는 KNHANES에서 근골격계 질환(골관절염 등) 문항이고, `HE_DM`은 1이 "정상"인 변수 | 당뇨 의사진단 `DE1_dg`, 치료 `DE1_31`(인슐린)·`DE1_32`(경구약)로 교체 | `config.py`, `labels.py` |
| 6 | 혈액검사도 진단 응답도 없는 사람이 0(정상)으로 들어감 | 판정 근거가 없으면 제외 | `labels.py` |
| 7 | 나이 제한이 없어 소아·청소년 포함 | 19세 이상만 (`MIN_AGE`) | `config.py`, `data.py` |
| 8 | 고혈압: 혈압 컬럼을 대문자(`HE_SBP`)로만 찾음, 혈압약 `DI1_2=5`(미복용)를 복용으로 셈 | 소문자·대문자 모두 찾기, 1~4만 복용 | `features.py` |
| 9 | 음주 빈도 "모름(9)"을 비음주(0)로 처리 | 결측 처리. "비해당(8, 평생 비음주)"은 0 | `features.py` |
| 10 | 흡연: 평생 5갑 미만(`BS1_1=1`)이 결측, 흡연량 888/999 코드가 그대로 계산됨 | 5갑 미만은 비흡연(표준 정의), 888/999는 결측 | `features.py` |
| 11 | 이상지질혈증 진단 변수 `DL1_dg` | `DI2_dg`(이상지질혈증 의사진단) 우선, 없으면 기존 방식 | `features.py` |
| 12 | 요당이 숫자 변환 없이 사용됨 | 숫자로 변환 | `features.py` |
| 13 | 클래스 가중치를 주면 확률이 부풀려져 calibration·리스크 점수가 틀어짐 | isotonic 보정(`CalibratedClassifierCV`, train 안에서 3-fold) 추가, 보정 전후 Brier 비교 | `evaluation.py`, `run_train.py` |
| 14 | 보고서에는 VIF ≥ 10 변수를 제거했다고 썼지만 코드에 VIF 계산이 없음 | VIF 계산 추가 (`outputs/vif.csv`) | `evaluation.py` |
| 15 | `전처리.py` 카이제곱 교차표가 잘못됨 (그룹1 값 × 그룹2 값) | 값 × 기간 교차표로 수정 | `period_test.py` |
| 16 | `전처리.py`가 숫자 코드 범주형까지 t-test 처리 | 값 종류가 10개 이하면 카이제곱 | `period_test.py` |
| 17 | 수백 개 변수를 p < 0.05로 판정 (다중검정) | Benjamini-Hochberg FDR 보정 q-value 추가, 유의 판정은 q < 0.05 | `period_test.py` |
| 18 | 트리 원-핫 인코더가 처음 보는 범주에서 오류 | `handle_unknown='ignore'` | `preprocessing.py` |

### BMI 결측 처리
가중평균보다 아래 순서가 낫습니다.

1. **키·몸무게로 다시 계산**: `HE_BMI`가 비어 있어도 `HE_ht`, `HE_wt`가 있으면 계산합니다. 원본도 이걸 의도했지만, `is None` 검사라서 NaN을 잡지 못했습니다.
2. **그래도 없으면 결측으로 둡니다.** 모델마다 처리가 다릅니다.
   - 로지스틱: 파이프라인의 `SimpleImputer`가 **train 데이터의 중앙값**으로 채웁니다. test 정보가 새지 않습니다.
   - 트리 모델: XGBoost·CatBoost·RF 모두 NaN을 직접 처리합니다. 결측인 사람을 어느 쪽 가지로 보낼지 학습하므로 따로 채우지 않는 편이 낫습니다.

가중평균이 맞지 않는 이유는 두 가지입니다.
- `bmi_cat`은 1/2/3 범주라서 평균을 내면 2.4 같은 값이 나와 의미가 없습니다.
- 조사 가중치(`wt_itvex`)로 평균을 내는 건 모집단 평균을 추정하는 방법이지, 개인의 결측값을 채우는 방법이 아닙니다.

결측률은 `outputs/missing_rate.csv`에 저장됩니다. 결측이 많다면(예: 5% 이상) 허리둘레·체중으로 BMI를 예측해 채우는 방법(`IterativeImputer`)을 고려할 수 있습니다.

### 클래스 가중치를 줄 때 주의할 점
- 가중치를 주면 당뇨 recall은 오르고 precision은 내려갑니다. 그래서 F1과 Accuracy가 원본과 다르게 나옵니다.
- 예측 확률이 실제 유병률보다 높게 나옵니다. 보정 전 calibration plot은 대각선 아래로 쳐지고 Brier score도 나빠집니다. 보고서의 확률 → 점수(PDO) 변환에는 **보정한 확률**을 쓰세요 (`calibrate()` 결과).
- AUC는 순위만 보므로 가중치의 영향을 거의 받지 않습니다.

---

## 3. 원자료로 꼭 확인할 것

원자료가 없는 PC에서 작업해서, KNHANES 코드값은 일반적인 정의에 맞춰 고쳤습니다. 원자료가 있는 PC에서 아래를 실행하면, .sav에 들어 있는 변수 설명과 값 라벨이 출력되고 `outputs/variable_check.csv`로 저장됩니다.

```powershell
python check_variables.py
```

특히 아래 항목을 보세요.

| 변수 | 확인할 것 |
|---|---|
| `DE1_dg`, `DE1_31`, `DE1_32` | 당뇨 의사진단·인슐린·경구약 문항이 맞는지, 1 = 있음인지 |
| `DM1_dg` ~ `DM8_dg`, `HE_DM` | 원본이 쓰던 변수가 정말 당뇨와 무관한지 (라벨에서 뺀 근거) |
| `educ` | 코드값. 1, 2가 있다면 현재 매핑(나머지 → 4)에서 최고 학력으로 들어갑니다 |
| `DI1_2` | 5가 "미복용"인지 |
| `BS3_2`, `BS2_1`, `BS6_3` | 비해당·모름 코드가 888/999인지 |
| `HE_Uglu` | 요당 코드 순서 (음성 → 강양성) |
| `HE_sbp` / `HE_SBP` | 실제 컬럼명 |

요당(glycosuria)도 혈당이 높을 때 나타나는 결과 지표라서 glucose만큼은 아니어도 누수 성격이 있습니다. 이번에는 요청대로 glucose만 뺐습니다. 논문에서는 요당을 넣은 모델과 뺀 모델을 함께 보여 주는 것을 권합니다.

---

## 4. 코드 구조

```
kscc_structured/
├── README.md
├── requirements.txt
├── check_variables.py      ← 원자료 변수 설명·코드값 확인
├── run_train.py            ← 모델 학습 전체 (원본 kscc.ipynb)
├── run_period_test.py      ← 기간별 검정 (원본 전처리.py)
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

### 원본 → 새 위치
| 원본 | 새 위치 |
|---|---|
| ipynb 셀 [3] 데이터 로드·필터 | `data.py` |
| 셀 [3] 파생변수 함수 | `features.py` |
| 셀 [3] `classify_diabetes` | `labels.py` |
| 셀 [4] X/y, 분할, 전처리기 | `config.py`, `preprocessing.py` |
| 셀 [5] 모델 정의·학습 | `models.py` |
| 셀 [5] `evaluate_model` | `evaluation.py` |
| 셀 [7] 로지스틱 OR | `evaluation.logistic_odds_ratios` |
| 셀 [8] 트리 중요도 | `evaluation.tree_feature_importance` |
| 셀 [9] 상관 히트맵 | `evaluation.plot_corr_heatmap` |
| 셀 [12] 튜닝 | `tuning.py` |
| 셀 [14] learning curve | `evaluation.plot_learning_curve` |
| 셀 [15] Train/Test AUC | `evaluation.train_test_auc` |
| 셀 [17] Brier·calibration | `evaluation.calibration_analysis`, `evaluation.calibrate` |
| `전처리.py` 전체 | `period_test.py` + `run_period_test.py` |

---

## 5. 실행

```powershell
pip install -r requirements.txt
python check_variables.py
python run_train.py
python run_period_test.py
```

데이터 경로는 `kscc/config.py`의 `DATA_DIR`에서 바꿉니다.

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
| `all_variables_test_results.csv`, `significant_variables.csv` | 기간별 검정 |
