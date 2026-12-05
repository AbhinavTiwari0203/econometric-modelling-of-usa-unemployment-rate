import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def metrics(data):
    data = data.copy()
    data["target_month"] = pd.to_datetime(data.target_month)
    data = data.dropna(subset=["actual", "forecast"])
    data["error"] = data.actual - data.forecast
    data["squared"] = data.error ** 2
    data["absolute"] = data.error.abs()
    selections = {
        "Full": data,
        "Pre2020": data[data.target_month.dt.year < 2020],
        "COVID_2020_2021": data[data.target_month.dt.year.between(2020, 2021)],
        "Post2021": data[data.target_month.dt.year >= 2022],
    }
    output = []
    for period, subset in selections.items():
        for (h, model), group in subset.groupby(["horizon", "model"]):
            output.append(dict(period=period, horizon=h, model=model, n=len(group),
                               RMSE_pp=np.sqrt(group.squared.mean()), MAE_pp=group.absolute.mean()))
    return pd.DataFrame(output)


def main():
    data = pd.concat([pd.DataFrame(json.loads(p.read_text())["forecasts"]) for p in sorted((ROOT / "archive/checkpoints").glob("core_h*.json"))], ignore_index=True)
    assert not data.duplicated(["origin", "horizon", "model"]).any()
    assert (pd.to_datetime(data.train_label_end) <= pd.to_datetime(data.origin)).all()
    output = metrics(data)
    ref = pd.read_csv(ROOT / "results/reference/metrics.csv")
    check = output.merge(ref, on=["period", "horizon", "model"], suffixes=("_computed", "_reference"), validate="one_to_one")
    assert len(check) == len(output)
    for col in ["RMSE_pp", "MAE_pp"]:
        np.testing.assert_allclose(check[col+"_computed"], check[col+"_reference"], atol=1e-10)
    np.testing.assert_array_equal(check.n_computed, check.n_reference)
    dest = ROOT / "results/reproduced"
    dest.mkdir(exist_ok=True)
    output.to_csv(dest / "metrics.csv", index=False)
    data.to_csv(dest / "forecasts.csv", index=False)
    print(f"Verified {len(data):,} archived forecasts and {len(check)} metric rows against the manuscript workbook.")


if __name__ == "__main__":
    main()
