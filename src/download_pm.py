"""Hourly PM2.5 from the US Embassy monitor in Sarajevo (OpenAQ location 9598, AirNow), public S3 archive.

usage: python src/download_pm.py [year ...]   (default: every year since 2018; one file per year in data/raw)
"""
import gzip, io, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

BUCKET = "https://openaq-data-archive.s3.amazonaws.com/"
PREFIX = "records/csv.gz/locationid=9598/"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
http = requests.Session()
http.mount("https://", HTTPAdapter(pool_maxsize=24, max_retries=Retry(4, backoff_factor=0.5, status_forcelist=[500, 503])))


def get(url):
    r = http.get(url, timeout=30)
    r.raise_for_status()
    return r.content


def download(year):
    xml = get(f"{BUCKET}?list-type=2&prefix={PREFIX}year={year}/").decode()
    assert "<IsTruncated>true" not in xml
    files = re.findall(r"<Key>([^<]+)</Key>", xml)
    with ThreadPoolExecutor(24) as pool:
        parts = list(pool.map(lambda k: pd.read_csv(io.BytesIO(gzip.decompress(get(BUCKET + k)))), files))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(RAW / f"embassy_{year}.parquet")
    print(year, len(files), "files,", len(df), "rows", flush=True)


if __name__ == "__main__":
    for y in map(int, sys.argv[1:] or range(2018, pd.Timestamp.now().year + 1)):
        download(y)
