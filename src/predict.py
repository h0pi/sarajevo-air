"""Daily live forecast. Runs shortly after midnight: day D = yesterday (last complete day), predicts D+1, D+2, D+3.

live/latest.json  newest forecast, for the website
live/log.csv      every forecast ever made, with the measured value filled in later
"""
import json
import os
import sys
import warnings
import pandas as pd
import requests
from build_dataset import OUT, ROOT, TZ, build, clean, daily_pm, daily_weather
from download_weather import CITY, MOUNTAIN, VARS
from models import Final, xy

warnings.filterwarnings("ignore")
LIVE = ROOT / "live"
LIVE.mkdir(exist_ok=True)
SENSOR = 5077681                      # current PM2.5 sensor of the embassy monitor (OpenAQ location 9598)


def get(url, params, headers=None):
    r = requests.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json()


def recent_pm(days=12):
    """Hourly values from the live OpenAQ API, stamped with the end of the hour like the archive."""
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:00:00Z")
    j = get(f"https://api.openaq.org/v3/sensors/{SENSOR}/measurements", {"datetime_from": since, "limit": 1000},
            {"X-API-Key": os.environ["OPENAQ_API_KEY"].strip()})
    d = pd.DataFrame([(r["period"]["datetimeTo"]["utc"], r["value"]) for r in j["results"]], columns=["t", "v"])
    return pd.Series(d.v.astype(float).values, index=pd.to_datetime(d.t, utc=True))


def hourly(url, place, variables, **extra):
    j = get(url, {**place, "hourly": ",".join(variables), "timezone": "UTC", "past_days": 1, "forecast_days": 5, **extra})
    h = pd.DataFrame(j["hourly"])
    return h.set_index(pd.to_datetime(h.pop("time")))


def main():
    s, _ = clean(recent_pm())
    pm = daily_pm(s)
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    day = today - pd.Timedelta(days=1)

    log = pd.read_csv(LIVE / "log.csv", parse_dates=["issued", "target"]) if (LIVE / "log.csv").exists() else pd.DataFrame()
    if len(log):
        log["actual"] = log.actual.fillna(log.target.map(pm.pm[pm.index <= day]).round(1))
        log.to_csv(LIVE / "log.csv", index=False)
        if (log.issued == day).any():
            sys.exit(print("forecast for", day.date(), "already made"))
    if day not in pm.index or pd.isna(pm.pm[day]):
        sys.exit(print(f"::warning::not enough measured hours on {day.date()}, no forecast today"))

    w = hourly("https://api.open-meteo.com/v1/forecast", CITY, VARS, models="ecmwf_ifs")
    w["temperature_mountain"] = hourly("https://api.open-meteo.com/v1/forecast", MOUNTAIN, ["temperature_2m"], models="ecmwf_ifs").temperature_2m
    weather = daily_weather(w)
    c = hourly("https://air-quality-api.open-meteo.com/v1/air-quality", {**CITY, "elevation": None}, ["pm2_5"]).pm2_5
    c = c.tz_localize("UTC").tz_convert(TZ)
    cams = c.groupby(c.index.tz_localize(None).normalize()).mean()

    x = build({1: weather, 2: weather, 3: weather}, pm, cams, need_target=False).loc[[day]]
    train = pd.read_csv(OUT / "dataset.csv", index_col=0, parse_dates=True)
    rows, days = [], []
    for k in (1, 2, 3):
        t = day + pd.Timedelta(days=k)
        if x[f"wind_d{k}"].isna().any():
            raise RuntimeError(f"no weather forecast for {t.date()}")
        p = float(Final().fit(*xy(train, k)).predict(xy(x, k, need_target=False)[0])[0])
        rows.append({"issued": day, "target": t, "lead": k, "model": round(p, 1), "same_as_today": round(pm.pm[day], 1),
                     "cams": round(cams.get(t, float("nan")), 1), "actual": None})
        days.append({"date": str(t.date()), "pm25": round(p, 1), "weather": {n: round(float(x[f"{n}_d{k}"].iloc[0]), 1)
                     for n in ("temp_min", "temp_max", "wind", "rain", "inversion")}})
    log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
    log.to_csv(LIVE / "log.csv", index=False)
    (LIVE / "latest.json").write_text(json.dumps({
        "made_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "last_day": {"date": str(day.date()), "pm25": round(pm.pm[day], 1)}, "forecast": days}, indent=1), encoding="utf8")
    old = train.pm_today.reindex(pm.index)
    print("largest difference to the archive on shared days:", (old - pm.pm).abs().max(), "over", (old - pm.pm).notna().sum(), "days")
    print(log.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
