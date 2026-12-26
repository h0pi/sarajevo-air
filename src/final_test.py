"""One-time honest test: train before TEST_START, predict afterwards with the weather FORECASTS that were available on the day."""
import warnings
import pandas as pd
from build_dataset import OUT
from models import TEST_START, Final, score, xy

warnings.filterwarnings("ignore")
read = lambda n: pd.read_csv(OUT / n, index_col=0, parse_dates=True)
df, fc = read("dataset.csv"), read("dataset_forecast.csv")
rows, out = [], []
for k in (1, 2, 3):
    x, y = xy(df[df.index < TEST_START - pd.Timedelta(days=4)], k)
    model = Final().fit(x, y)
    xt, yt = xy(fc[fc.index >= TEST_START], k)
    cams = fc.loc[xt.index, f"cams_d{k}"]
    p = pd.DataFrame({"stvarno": yt, "model": model.predict(xt), "isto kao danas": xt.pm_today, "CAMS": cams})
    xa, _ = xy(df, k)
    p["model, stvarno vrijeme"] = model.predict(xa.loc[xt.index])      # upper bound: perfect weather forecast
    p = p.dropna()
    rows += [{"dan": k, "metoda": c, **score(p.stvarno, p[c])} for c in p.columns[1:]]
    out.append(p.assign(dan=k))
r = pd.DataFrame(rows).round(2)
r.to_csv(OUT.parent / "analysis" / "final_test.csv", index=False)
pd.concat(out).round(1).to_csv(OUT.parent / "analysis" / "final_predictions.csv")
print(r.to_string(index=False))
