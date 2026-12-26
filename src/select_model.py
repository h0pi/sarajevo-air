"""Compares the candidates on older years only: train on everything before a season, check on that season (Oct-Sep).
Data from TEST_START on is never touched here."""
import warnings
import pandas as pd
from build_dataset import OUT
from models import Final, TEST_START, candidates, score, xy

warnings.filterwarnings("ignore")
GAP = pd.Timedelta(days=4)
df = pd.read_csv(OUT / "dataset.csv", index_col=0, parse_dates=True)
df = df[df.index < TEST_START - GAP]
rows = []
for k in (1, 2, 3):
    x, y = xy(df, k)
    preds = {}
    for year in (2021, 2022, 2023, 2024):
        a, b = pd.Timestamp(year, 10, 1), pd.Timestamp(year + 1, 10, 1)
        tr, va = x.index < a - GAP, (x.index >= a) & (x.index < b)
        odd = (x.index >= "2023-07-01") & (x.index < "2024-08-01")      # possible instrument offset
        preds.setdefault("isto kao danas", []).append(x.pm_today[va])
        for name, m in {**candidates(), "prosjek lgbm log + rf": Final()}.items():
            preds.setdefault(name, []).append(pd.Series(m.fit(x[tr], y[tr]).predict(x[va]), x.index[va]))
            if name == "lgbm 7 log" or name == "rf log":
                preds.setdefault(name + " bez 23/24", []).append(pd.Series(m.fit(x[tr & ~odd], y[tr & ~odd]).predict(x[va]), x.index[va]))
    for name, p in preds.items():
        p = pd.concat(p)
        rows.append({"dan": k, "model": name, **score(y.loc[p.index], p)})
r = pd.DataFrame(rows).round(2)
r.to_csv(OUT.parent / "analysis" / "selection.csv", index=False)
for k in (1, 2, 3):
    print(r[r.dan == k].sort_values("MAE").to_string(index=False), "\n")
