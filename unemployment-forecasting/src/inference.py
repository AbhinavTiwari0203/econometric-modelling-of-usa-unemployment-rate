from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[1]


def hac_se(values, lag):
    v = np.asarray(values, dtype=float)
    n = len(v)
    centered = v - v.mean()
    variance = centered @ centered / n
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k]) / n
    return np.sqrt(max(variance, 0) / n)


def compare(data, row):
    subset = data[(data.horizon == row.horizon) & data.model.isin([row.reference, row.candidate])]
    wide = subset.pivot(index="target_month", columns="model", values="forecast")
    actual = subset.groupby("target_month").actual.first()
    paired = wide.join(actual).dropna()
    month = paired.index.to_period("M").asi8
    blocks = paired.groupby(np.r_[False, np.diff(month) != 1].cumsum())
    p = max((block for _, block in blocks), key=len)
    e0 = p.actual - p[row.reference]
    e1 = p.actual - p[row.candidate]
    loss = e0**2 - e1**2
    if row.test == "CW":
        loss += (p[row.reference] - p[row.candidate])**2
    n = len(loss)
    se = hac_se(loss, row.HAC_lags)
    stat = loss.mean() / se if se > 0 else 0.
    if row.test == "DM":
        h = row.horizon
        stat *= np.sqrt((n + 1 - 2*h + h*(h-1)/n)/n)
        probability = 2*t.sf(abs(stat), n-1)
    else:
        probability = norm.sf(stat)
    return dict(test=row.test, horizon=row.horizon, reference=row.reference, candidate=row.candidate,
                n_test=n, statistic=stat, p_value=probability)


def main():
    data = pd.read_csv(ROOT / "results/original_tables/all_forecasts.csv", parse_dates=["target_month"])
    expected = pd.read_csv(ROOT / "results/original_tables/DM_CW_tests.csv")
    result = pd.DataFrame([compare(data, row) for row in expected.itertuples()])
    for _, idx in result.groupby("test").groups.items():
        ordered = result.loc[idx].sort_values("p_value")
        result.loc[ordered.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(ordered.p_value.to_numpy() * np.arange(len(ordered), 0, -1)))
    dest = ROOT / "results/reproduced"
    dest.mkdir(exist_ok=True)
    result.to_csv(dest / "DM_CW_tests.csv", index=False)
    print("Maximum absolute differences from archived tests:")
    for col in ["statistic", "p_value", "p_holm"]:
        np.testing.assert_allclose(result[col], expected[col], atol=1e-10)
        print(col, (result[col] - expected[col]).abs().max())


if __name__ == "__main__":
    main()
