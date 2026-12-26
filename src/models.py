"""Candidate models and the feature list, shared by selection and the final test."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

PM = ["pm_today", "pm_yesterday", "pm_2days_ago", "pm_mean_7d", "pm_max_today", "pm_evening"]
DAY = ["temp_mean", "temp_min", "temp_max", "wind", "humidity", "rain", "pressure", "cloud", "inversion", "month", "weekday", "day_off"]
BETWEEN = ["wind", "inversion", "rain", "temp_mean", "cloud"]
TEST_START = pd.Timestamp("2025-10-01")
COLD, DIRTY = [10, 11, 12, 1, 2, 3], 75      # cold half-year; "dirty" day = daily mean above 75


def xy(df, k, need_target=True):
    """Inputs + target for the model that predicts k days ahead (rows without a measured target are dropped).
    18 inputs, plus the weather of the days in between: pollution builds up over several calm days (5 more for k=2, 10 for k=3)."""
    d = df[df[f"target_d{k}"].notna()] if need_target else df
    x = d[PM + [f"{c}_d{k}" for c in DAY]].copy()
    x.columns = PM + DAY
    for j in range(1, k):
        for c in BETWEEN:
            x[f"{c}_{j}"] = d[f"{c}_d{j}"]
    return x, d[f"target_d{k}"]


def for_ridge(x):
    x = x.copy()
    x[PM] = np.log1p(x[PM])
    m = 2 * np.pi * x.pop("month") / 12
    x["month_sin"], x["month_cos"] = np.sin(m), np.cos(m)
    return x


def logged(m):
    return TransformedTargetRegressor(m, func=np.log1p, inverse_func=np.expm1)


def candidates():
    ridge = lambda: make_pipeline(FunctionTransformer(for_ridge), SimpleImputer(strategy="median"), StandardScaler(), Ridge(10))
    rf = lambda leaf: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(300, min_samples_leaf=leaf, max_features=0.5, n_jobs=6, random_state=42))
    lgbm = lambda leaves, obj: LGBMRegressor(objective=obj, n_estimators=400, learning_rate=0.03, num_leaves=leaves, min_child_samples=20, subsample=0.8,
                                             subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, random_state=42, n_jobs=6, verbose=-1)
    return {"ridge log": logged(ridge()), "rf": rf(3), "rf log": logged(rf(3)), "rf leaf8 log": logged(rf(8)),
            "lgbm 7": lgbm(7, "l2"), "lgbm 7 log": logged(lgbm(7, "l2")), "lgbm 15 log": logged(lgbm(15, "l2")), "lgbm 7 mae": lgbm(7, "l1")}


class Final:
    """The chosen model: mean of LightGBM (log target, steadier on normal days) and Random Forest (better on dirty days)."""
    def fit(self, x, y):
        c = candidates()
        self.parts = [c["lgbm 7 log"].fit(x, y), c["rf"].fit(x, y)]
        return self

    def predict(self, x):
        return sum(m.predict(x) for m in self.parts) / 2


def score(y, p):
    cold = y.index.month.isin(COLD)
    y, p = y[cold], pd.Series(p, y.index)[cold]
    e, hi = p - y, y > DIRTY
    return {"MAE": e.abs().mean(), "RMSE": (e ** 2).mean() ** .5, "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "MAE_dirty": e[hi].abs().mean(), "bias_dirty": e[hi].mean(), "n": len(y), "n_dirty": int(hi.sum())}
