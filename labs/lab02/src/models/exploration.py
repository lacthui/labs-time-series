"""Training-only exploratory analysis and transformations for monthly series."""

from typing import Any, Dict

import pandas as pd

from src.datasets.loader import detect_iqr_outliers, inspect_series_summary
from src.models.decomposition import compare_stl_vs_classical
from src.models.stationarity import (
    apply_differencing,
    apply_log_transform,
    compute_acf_pacf_values,
    format_kpss_pvalue,
    run_adf_test,
    run_kpss_test,
)


def explain_differencing(data: Dict[str, Any]) -> str:
    """Explain the candidate differencing orders using published Train diagnostics."""
    tests = {row["name"]: row for row in data["transformations"]}
    seasonal = tests["diff12"]
    combined = tests["diff1_diff12"]
    if seasonal["is_stationary"] and seasonal["kpss_is_stationary"]:
        conclusion = (
            "Ưu tiên kiểm tra d=0, D=1 vì sai phân 12 tháng đã được ADF và KPSS hỗ trợ. "
            "d=1, D=1 vẫn là ứng viên đối chiếu; sai phân thêm có thể làm mất thông tin."
        )
    elif combined["is_stationary"] and combined["kpss_is_stationary"]:
        conclusion = (
            "Xét d=1, D=1 vì sai phân kết hợp được cả hai kiểm định hỗ trợ, "
            "trong khi sai phân mùa vụ riêng chưa có bằng chứng đồng thuận."
        )
    else:
        conclusion = "Các kiểm định chưa hỗ trợ rõ một bậc sai phân; cần xem thêm đồ thị và ACF."
    seasonal_lags = [
        lag for lag in data["acf_pacf"]["diff1"]["sig_acf_bartlett_lags"] if lag % 12 == 0
    ]
    log_diff = tests["log_diff1"]
    return (
        "s=12 tương ứng chu kỳ năm của dữ liệu tháng. "
        + conclusion
        + f" Sau diff1, ACF vượt dải Bartlett tại các lag mùa vụ {seasonal_lags}. "
        + f"log_diff1 có ADF p={log_diff['p_value']:.3g}, KPSS p{format_kpss_pvalue(log_diff['kpss_pvalue'])}. "
        + "Các bậc AR và MA được đối chiếu với ACF/PACF và chẩn đoán phần dư."
    )


def analyze_training_series(train: pd.Series, period: int = 12) -> Dict[str, Any]:
    """Build descriptive evidence and transformation diagnostics from Train only."""
    logged = apply_log_transform(train)
    series = {
        "raw": train,
        "log": logged,
        "diff1": apply_differencing(train, d=1),
        "diff12": apply_differencing(train, d=0, D=1, s=period),
        "diff1_diff12": apply_differencing(train, d=1, D=1, s=period),
        "log_diff1": apply_differencing(logged, d=1),
        "log_diff12": apply_differencing(logged, d=0, D=1, s=period),
        "log_diff1_diff12": apply_differencing(logged, d=1, D=1, s=period),
    }
    transformations = []
    for name, values in series.items():
        transformations.append({
            "name": name,
            "count": len(values),
            "std": round(float(values.std()), 6),
            **run_adf_test(values, name=name),
            **run_kpss_test(values, name=name),
        })

    monthly = train.groupby(train.index.month).agg(["count", "mean", "median", "std"])
    monthly_rows = [
        {"month": int(month), **{key: round(float(value), 4) for key, value in row.items()}}
        for month, row in monthly.iterrows()
    ]
    outliers = detect_iqr_outliers(train)
    outliers["monthly_context"] = [
        {
            "date": date,
            "value": value,
            "month_median": round(float(monthly.loc[pd.Timestamp(date).month, "median"]), 4),
        }
        for date, value in zip(outliers["dates"], outliers["values"])
    ]
    decomposition = compare_stl_vs_classical(train, period=period)
    acf_values = {
        name: compute_acf_pacf_values(series[name], nlags=36)
        for name in ("diff1", "diff1_diff12")
    }
    acf_summary = {
        name: {
            key: values[key]
            for key in ("nlags", "conf_bound", "sig_acf_lags", "sig_acf_bartlett_lags", "sig_pacf_lags")
        }
        for name, values in acf_values.items()
    }
    tests = {row["name"]: row for row in transformations}
    def test_result(name: str) -> str:
        row = tests[name]
        return f"ADF p={row['p_value']:.3g}, KPSS p{format_kpss_pvalue(row['kpss_pvalue'])}"

    seasonal_only = tests["diff12"]
    if seasonal_only["is_stationary"] and seasonal_only["kpss_is_stationary"]:
        seasonal_decision = (
            "diff12 phù hợp tính dừng theo cả ADF và KPSS ở mức 5%; "
            "d=0, D=1 là ứng viên cần đối chiếu với d=1, D=1 để tránh sai phân quá mức."
        )
    else:
        seasonal_decision = (
            "diff12 chưa có bằng chứng tính dừng đồng thuận từ ADF và KPSS; "
            "xem xét d=1, D=1 và đối chiếu với các biến đổi khác."
        )
    decisions = [
        f"Chu kỳ s={period} tương ứng một năm của chuỗi tháng.",
        f"Xét d=1 trên chuỗi gốc {test_result('raw')} và diff1 {test_result('diff1')}.",
        f"Xét D=1 qua diff12 {test_result('diff12')} và diff1_diff12 {test_result('diff1_diff12')}.",
        seasonal_decision,
        "Đối chiếu ACF/PACF tại lag thường và bội số của chu kỳ để đề xuất p, q, P, Q. "
        "Kiểm tra các ứng viên bằng chẩn đoán phần dư và sai số dự báo.",
    ]
    rolling = train.rolling(period)
    summary = {
        "eda": {
            **inspect_series_summary(train),
            "median": round(float(train.median()), 4),
            "rolling_window": period,
            "last_rolling_mean": round(float(rolling.mean().iloc[-1]), 4),
            "last_rolling_std": round(float(rolling.std().iloc[-1]), 4),
        },
        "monthly": monthly_rows,
        "outliers": outliers,
        "decomposition": {key: value for key, value in decomposition.items() if key != "series"},
        "transformations": transformations,
        "acf_pacf": acf_summary,
        "decisions": decisions,
    }
    return {"summary": summary, "series": series, "acf": acf_values, "decomposition": decomposition}
