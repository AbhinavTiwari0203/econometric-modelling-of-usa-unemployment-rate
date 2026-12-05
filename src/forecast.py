import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 3, 6, 12)
START = pd.Timestamp("1967-01-01")


def load_data():
    features = pd.read_csv(ROOT / "data/processed/features_core.csv", parse_dates=["origin"]).set_index("origin").sort_index()
    series = pd.read_csv(ROOT / "data/processed/transformed_monthly.csv", parse_dates=["date"]).set_index("date").sort_index()
    return features, series


def ols(x, y, point):
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    bic = len(y) * np.log(max(np.mean(residual ** 2), 1e-15)) + len(beta) * np.log(len(y))
    return float(np.r_[1, point] @ beta), bic


def models(params, include_xgb=True):
    estimators = {
        "ElasticNet": make_pipeline(StandardScaler(), ElasticNet(max_iter=30000, **params["ElasticNet"])),
        "RandomForest": RandomForestRegressor(n_estimators=250, bootstrap=True, max_features=.8, random_state=42, n_jobs=2, **params["RandomForest"]),
    }
    if include_xgb:
        from xgboost import XGBRegressor
        estimators["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=.05, subsample=.9, colsample_bytree=.9, reg_lambda=10, random_state=42, n_jobs=2, **params["XGBoost"])
    return estimators


def archived_parameters(h, origin):
    checkpoint = json.loads((ROOT / f"archive/checkpoints/core_h{h}.json").read_text())
    params = {}
    for row in checkpoint["tuning_log"]:
        if pd.Timestamp(row["origin"]) <= origin:
            params[row["model"]] = {k.removeprefix("model__"): v for k, v in row["params"].items()}
    return params


def run(h, origins, include_ml=True, include_xgb=True):
    f, s = load_data()
    ar2 = ["u0", "du0"]
    macro = [c for c in f if "_L" in c]
    arx = ar2 + macro
    specs = {"AR1": ["u0"], "AR2": ar2, "Gap_AR2": ["g0", "g1"],
             "Gap_ECM": ["g0", "du0"], "ARX": arx,
             "Gap_ARX": ["g0", "du0"] + macro}
    y = s.unrate.shift(-h) - s.unrate
    gap_y = s.gap.shift(-h) - s.gap
    rows = []
    for origin in origins:
        target = origin + pd.DateOffset(months=h)
        if origin not in f.index or target not in s.index or target > s.unrate.last_valid_index():
            continue
        point = f.loc[origin]
        if point[["u0", "du0", "g0", "g1"] + macro].isna().any():
            continue
        # Training targets must mature by the forecast origin.
        train = f.loc[START:origin - pd.DateOffset(months=h)].copy()
        train["y"] = y
        train["gap_y"] = gap_y
        train = train.dropna(subset=["y", "gap_y"] + list(set(arx + ["g0", "g1"])))
        if len(train) < 180:
            continue
        forecasts = {"Naive": 0.0}
        for name, cols in specs.items():
            response = "gap_y" if name == "Gap_AR2" else "y"
            forecasts[name] = ols(train[cols].values, train[response].values, point[cols].values)[0]
        lag_cols = ["u0"] + [f"du{i}" for i in range(11)]
        bic_train = train.dropna(subset=lag_cols)
        candidates = [ols(bic_train[lag_cols[:p]].values, bic_train.y.values, point[lag_cols[:p]].values) for p in range(1, 13) if point[lag_cols[:p]].notna().all()]
        forecasts["AR_BIC"] = min(candidates, key=lambda x: x[1])[0]
        if include_ml:
            for name, model in models(archived_parameters(h, origin), include_xgb).items():
                model.fit(train[arx].values, train.y.values)
                forecasts[name] = float(model.predict(point[arx].values.reshape(1, -1))[0])
        for name, change in forecasts.items():
            rows.append(dict(origin=origin, target_month=target, horizon=h, model=name,
                             actual=s.at[target, "unrate"], forecast=point.u0 + change,
                             n_train=len(train), train_label_end=train.index[-1] + pd.DateOffset(months=h)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--linear-only", action="store_true")
    parser.add_argument("--skip-xgboost", action="store_true")
    args = parser.parse_args()
    origins = pd.date_range("1999-12-01", "2026-06-01", freq="MS")
    if not args.full:
        origins = origins[:12]
    out = ROOT / "results/reconstructed"
    out.mkdir(parents=True, exist_ok=True)
    frames = [run(h, origins, not args.linear_only, not args.skip_xgboost) for h in HORIZONS]
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(out / "forecasts.csv", index=False)
    from evaluate import metrics
    metrics(data).to_csv(out / "metrics.csv", index=False)
    print(f"Generated {len(data):,} forecasts in {out}")


if __name__ == "__main__":
    main()
