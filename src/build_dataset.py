"""Builds the daily modelling tables from data/raw.

data/dataset.csv           one row per day, weather of the target days = ECMWF analysis (what really happened) -> training
data/dataset_forecast.csv  same columns, weather = archived ECMWF forecasts made 1/2/3 days earlier  -> honest testing

A forecast is issued at the end of day D. Everything about pollution comes from day D or earlier; suffix _d1/_d2/_d3 is the target day.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data"
TZ, MIN_HOURS = "Europe/Sarajevo", 18
HOLIDAYS = {(1, 1), (1, 2), (3, 1), (5, 1), (5, 2), (5, 9), (11, 25)}   # fixed-date holidays, Federation of BiH


def clean_pm():
    d = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("embassy_2*.parquet"))])
    return clean(pd.Series(d.value.astype(float).values, index=pd.to_datetime(d.datetime, utc=True)))


def clean(s):
    s = s.sort_index()
    s = s[~s.index.duplicated()].asfreq("h")
    n = {"measured rows": int(s.notna().sum()), "-999 (no data)": int((s == -999).sum()), "985 (instrument limit)": int((s >= 985).sum())}
    s = s.mask((s < -10) | (s >= 985))
    around = pd.concat([s.shift(k) for k in (-3, -2, -1, 1, 2, 3)], axis=1).median(axis=1)
    spike = (s > 200) & (s > 4 * around)                 # one-hour jump that the neighbouring hours do not support
    n["isolated spikes"] = int(spike.sum())
    s = s.mask(spike).clip(lower=0)                      # small negatives are normal instrument noise around zero
    n["valid hours"] = int(s.notna().sum())
    return s.tz_convert(TZ), n


def daily_pm(s):
    day = s.index.tz_localize(None).normalize()
    g = s.groupby(day)
    enough = (g.count() >= MIN_HOURS) & (g.max() > 0)      # a whole day of zeros is a stuck instrument
    ev = s[s.index.hour >= 18]
    ev = ev.groupby(ev.index.tz_localize(None).normalize())
    return pd.DataFrame({"pm": g.mean().where(enough), "pm_max": g.max().where(enough),
                         "pm_evening": ev.mean().where(ev.count() >= 4)}).asfreq("D")


def daily_weather(h):
    h = h.tz_localize("UTC").tz_convert(TZ)
    g = h.groupby(h.index.tz_localize(None).normalize())
    w = pd.DataFrame({
        "temp_mean": g.temperature_2m.mean(), "temp_min": g.temperature_2m.min(), "temp_max": g.temperature_2m.max(),
        "wind": g.wind_speed_10m.mean(), "humidity": g.relative_humidity_2m.mean(),
        "rain": g.precipitation.sum(min_count=20), "pressure": g.pressure_msl.mean(), "cloud": g.cloud_cover.mean(),
        "inversion": g.temperature_mountain.mean() - g.temperature_2m.mean()})
    return w.where(g.temperature_2m.count() >= 20)


def build(weather_by_lead, pm, cams, need_target=True):
    x = pd.DataFrame(index=pm.index)
    x["pm_today"], x["pm_yesterday"], x["pm_2days_ago"] = pm.pm, pm.pm.shift(1), pm.pm.shift(2)
    x["pm_mean_7d"] = pm.pm.rolling(7, min_periods=4).mean()
    x["pm_max_today"], x["pm_evening"] = pm.pm_max, pm.pm_evening
    for k in (1, 2, 3):
        t = x.index + pd.Timedelta(days=k)
        x[[f"{c}_d{k}" for c in weather_by_lead[k]]] = weather_by_lead[k].reindex(t).values
        x[f"month_d{k}"], x[f"weekday_d{k}"] = t.month, t.day_of_week
        x[f"day_off_d{k}"] = [int(d.day_of_week >= 5 or (d.month, d.day) in HOLIDAYS) for d in t]
    for k in (1, 2, 3):
        x[f"cams_d{k}"] = cams.reindex(x.index + pd.Timedelta(days=k)).values      # benchmark only, never an input
    for k in (1, 2, 3):
        x[f"target_d{k}"] = pm.pm.shift(-k)
    x.index.name = "date"
    if not need_target:
        return x
    return x[x.pm_today.notna() & x[["target_d1", "target_d2", "target_d3"]].notna().any(axis=1)]


if __name__ == "__main__":
    s, n = clean_pm()
    pm = daily_pm(s)
    c = pd.read_parquet(RAW / "cams.parquet").pm2_5.tz_localize("UTC").tz_convert(TZ)
    cams = c.groupby(c.index.tz_localize(None).normalize()).mean()
    actual = daily_weather(pd.read_parquet(RAW / "weather_actual.parquet"))
    f = pd.read_parquet(RAW / "weather_forecast.parquet")
    lead = {k: daily_weather(f[[c for c in f if c.endswith(f"day{k}")]].rename(columns=lambda c: c.replace(f"_previous_day{k}", ""))) for k in (1, 2, 3)}
    a = build({1: actual, 2: actual, 3: actual}, pm, cams)
    b = build(lead, pm, cams)
    b = b[b.temp_mean_d3.notna()]
    a.round(2).to_csv(OUT / "dataset.csv"); b.round(2).to_csv(OUT / "dataset_forecast.csv")
    print(n); print("dataset", a.shape, a.index.min().date(), a.index.max().date()); print("forecast", b.shape, b.index.min().date(), b.index.max().date())
