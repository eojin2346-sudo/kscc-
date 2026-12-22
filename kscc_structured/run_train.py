"""모델 학습 전체 파이프라인.

    python run_train.py                 # 전체 (베이스라인 → 튜닝 → 과적합 → 보정)
    python run_train.py --skip-tuning   # 베이스라인만

결과 표와 그림은 outputs/ 에 저장된다.
"""
import argparse

import pandas as pd

from kscc import config
from kscc.data import filter_population, load_knhanes
from kscc.evaluation import (calibrate, calibration_analysis, evaluate_all,
                             logistic_odds_ratios, plot_corr_heatmap, plot_learning_curve,
                             train_test_auc, tree_feature_importance, vif_table)
from kscc.features import add_derived_features, add_lab_features
from kscc.labels import add_label
from kscc.models import build_baseline_models, fit_all
from kscc.preprocessing import make_xy, split
from kscc.tuning import tune_models


def build_dataset():
    """1) 불러오기 → 2) 남성·성인 필터 → 3) 파생변수 → 4) 라벨."""
    df = load_knhanes(config.MODEL_YEARS, year_col="YEAR")
    df = filter_population(df)
    df = add_derived_features(df)
    df = add_lab_features(df)
    df = add_label(df)
    return df


def report_missing(X, out):
    miss = X.isna().mean().sort_values(ascending=False).rename("missing_rate").round(4)
    print("\n결측률 (상위 10)")
    print(miss.head(10))
    miss.to_csv(out / "missing_rate.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tuning", action="store_true")
    args = ap.parse_args()

    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- 데이터 ----------------
    df = build_dataset()
    X, y = make_xy(df)
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"n = {len(X)}  (train {len(X_train)}, test {len(X_test)}), "
          f"당뇨 비율 {y.mean():.3f}, 입력 변수 {X.shape[1]}개")
    report_missing(X, out)

    # ---------------- 다중공선성 ----------------
    vif = vif_table(X_train)
    print("\nVIF (상위 5)")
    print(vif.head().round(2))
    vif.to_csv(out / "vif.csv")

    # ---------------- 베이스라인 ----------------
    base = fit_all(build_baseline_models(X_train, y_train), X_train, y_train)
    evaluate_all(base, X_test, y_test).to_csv(out / "baseline_results.csv")

    # ---------------- 변수 영향력 ----------------
    logistic_odds_ratios(base["Logistic regression"]).to_csv(out / "logistic_odds_ratios.csv")
    trees = {k: v for k, v in base.items() if k != "Logistic regression"}
    for name, s in tree_feature_importance(trees).items():
        s.to_csv(out / f"importance_{name.replace(' ', '_')}.csv")
    plot_corr_heatmap(X_train, save_path=out / "corr_heatmap.png")

    if args.skip_tuning:
        return

    # ---------------- 튜닝 ----------------
    best, _ = tune_models(base, X_train, y_train)
    evaluate_all(best, X_test, y_test).to_csv(out / "tuned_results.csv")

    # ---------------- 과적합 확인 ----------------
    rows = []
    for name in ("XGBoost (tuned)", "CatBoost (tuned)"):
        tag = name.split(" ")[0]
        plot_learning_curve(best[name], X_train, y_train, title=name,
                            save_path=out / f"learning_curve_{tag}.png")
        tr, te = train_test_auc(tag, best[name], X_train, y_train, X_test, y_test)
        rows.append({"model": name, "train_auc": tr, "test_auc": te, "gap": tr - te})
    pd.DataFrame(rows).round(4).to_csv(out / "overfit_check.csv", index=False)

    # ---------------- 보정 (가중치 때문에 부풀려진 확률 → 실제 비율) ----------------
    briers = []
    for name, model in best.items():
        tag = name.split(" (")[0].replace(" ", "_")
        raw = calibration_analysis(name, model, X_test, y_test,
                                   save_path=out / f"calibration_{tag}_raw.png")
        cal_model = calibrate(model, X_train, y_train)
        cal = calibration_analysis(f"{name} + isotonic", cal_model, X_test, y_test,
                                   save_path=out / f"calibration_{tag}_isotonic.png")
        briers.append({"model": name, "brier_raw": raw, "brier_calibrated": cal})
    pd.DataFrame(briers).round(4).to_csv(out / "brier_scores.csv", index=False)


if __name__ == "__main__":
    main()
