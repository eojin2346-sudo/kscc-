"""2013~2018 vs 2019~2023 변수별 분포 차이 검정 (원본 전처리.py).

    python run_period_test.py

outputs/all_variables_test_results.csv, outputs/significant_variables.csv 생성.
significant_variables.csv 는 FDR(BH) 보정 q < 0.05 기준이다.
"""
from kscc import config
from kscc.data import load_knhanes
from kscc.period_test import compare_periods, significant


def main():
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    df = load_knhanes(config.PERIOD_TEST_YEARS, year_col="year", skip_missing=False)
    result = compare_periods(df, year_col="year")

    result.to_csv(out / "all_variables_test_results.csv", index=False, encoding="utf-8-sig")
    significant(result).to_csv(out / "significant_variables.csv", index=False,
                               encoding="utf-8-sig")
    print(f"검정 변수 {len(result)}개, FDR 보정 후 유의 {len(significant(result))}개")


if __name__ == "__main__":
    main()
