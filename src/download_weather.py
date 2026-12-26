"""Weather for Sarajevo from Open-Meteo, ECMWF IFS 9 km: the analysis (what happened) and archived forecasts made 1-3 days ahead.

Both come from the same model and grid. ERA5 (25 km) was rejected: it puts the city and the mountain at the same
height, so it cannot see temperature inversions. Only variables that exist in BOTH sources are used.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
CITY = {"latitude": 43.856, "longitude": 18.397, "elevation": "nan"}      # nan = real grid height, no lapse-rate correction
MOUNTAIN = {"latitude": 43.704, "longitude": 18.257, "elevation": "nan"}   # Bjelasnica
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation", "pressure_msl", "cloud_cover"]
END = (pd.Timestamp.now() - pd.Timedelta(days=6)).strftime("%Y-%m-%d")


def fetch(url, place, hourly, start, **extra):
    r = requests.get(url, params={**place, "hourly": ",".join(hourly), "start_date": start, "end_date": END,
                                  "timezone": "UTC", **extra}, timeout=100)
    r.raise_for_status()
    j = r.json()
    print(url.split("/")[2], start, "grid height", j.get("elevation"), flush=True)
    d = pd.DataFrame(j["hourly"]); d["time"] = pd.to_datetime(d.time)
    return d.set_index("time")


def actual():
    url = "https://archive-api.open-meteo.com/v1/archive"
    d = fetch(url, CITY, VARS, "2018-01-01", models="ecmwf_ifs")
    d["temperature_mountain"] = fetch(url, MOUNTAIN, ["temperature_2m"], "2018-01-01", models="ecmwf_ifs").temperature_2m
    d.to_parquet(RAW / "weather_actual.parquet")


def forecasts():
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    names = [f"{v}_previous_day{k}" for v in VARS for k in (1, 2, 3)]
    d = fetch(url, CITY, names, "2024-02-01", models="ecmwf_ifs")
    m = fetch(url, MOUNTAIN, [f"temperature_2m_previous_day{k}" for k in (1, 2, 3)], "2024-02-01", models="ecmwf_ifs")
    for k in (1, 2, 3):
        d[f"temperature_mountain_previous_day{k}"] = m[f"temperature_2m_previous_day{k}"]
    d.to_parquet(RAW / "weather_forecast.parquet")


def cams():
    d = fetch("https://air-quality-api.open-meteo.com/v1/air-quality", {**CITY, "elevation": None}, ["pm2_5"], "2018-01-01")
    d.to_parquet(RAW / "cams.parquet")


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        for f in [pool.submit(x) for x in (actual, forecasts, cams)]:
            f.result()
