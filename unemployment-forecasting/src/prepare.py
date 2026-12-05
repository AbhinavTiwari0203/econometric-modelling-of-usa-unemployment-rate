from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MACRO = ("payroll_growth", "log_claims_per1000", "ip_growth", "hours_change",
         "participation_change", "term_spread", "inflation_log_yoy")


def build(raw):
    raw = raw.sort_index().asfreq("MS")
    t = pd.DataFrame(index=raw.index)
    t["unrate"] = raw.UNRATE
    t["du"] = raw.UNRATE.diff()
    t["nrou"] = raw.NROU
    t["gap"] = raw.UNRATE - raw.NROU
    t["payroll_growth"] = 100 * np.log(raw.PAYEMS).diff()
    t["claims_per1000"] = raw.IC4WSA / raw.CLF16OV
    t["log_claims_per1000"] = np.log(t.claims_per1000)
    t["ip_growth"] = 100 * np.log(raw.INDPRO).diff()
    t["hours_change"] = raw.AWHMAN.diff()
    t["participation_change"] = raw.CIVPART.diff()
    t["term_spread"] = raw.GS10 - raw.TB3MS
    t["inflation_log_yoy"] = 100 * np.log(raw.CPIAUCSL).diff(12)
    t["jolts_rate"] = raw.JTSJOR
    t["recession_ex_post"] = raw.USRECM
    f = pd.DataFrame({"u0": t.unrate}, index=t.index)
    for lag in range(11):
        f[f"du{lag}"] = t.du.shift(lag)
    f["g0"] = t.gap
    f["g1"] = t.gap.shift(1)
    for name in MACRO:
        for lag in range(3):
            f[f"{name}_L{lag}"] = t[name].shift(lag + 1)
    return t, f


def main():
    raw = pd.read_csv(ROOT / "data/processed/raw_monthly.csv", parse_dates=["date"]).set_index("date")
    t, f = build(raw)
    for generated, name, date in [(t, "transformed_monthly", "date"), (f, "features_core", "origin")]:
        expected = pd.read_csv(ROOT / f"data/processed/{name}.csv", parse_dates=[date]).set_index(date)
        pd.testing.assert_index_equal(generated.index, expected.index, check_names=False)
        np.testing.assert_allclose(generated[expected.columns], expected, atol=1e-10, equal_nan=True)
    print(f"Validated {len(t)} monthly observations and {len(f.columns)} forecasting features.")


if __name__ == "__main__":
    main()
