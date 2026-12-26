"""Exploratory charts -> analysis/*.png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from build_dataset import OUT, ROOT, clean_pm

BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
                     "ytick.major.size": 0, "xtick.major.size": 0})
DIR = ROOT / "analysis"
DIR.mkdir(exist_ok=True)
UNIT = "PM2.5 (µg/m³)"


def save(fig, name, title, sub):
    fig.suptitle(title, x=0.01, y=0.99, ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.905, sub, ha="left", va="top", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(DIR / name, dpi=130)
    plt.close(fig)


def bars(ax, x, y, **k):
    b = ax.bar(x, y, width=0.68, color=BLUE, **k)
    ax.bar_label(b, fmt="%.0f", padding=3, color=INK)


a = pd.read_csv(OUT / "dataset.csv", index_col=0, parse_dates=True)
f = pd.read_csv(OUT / "dataset_forecast.csv", index_col=0, parse_dates=True)
hours, _ = clean_pm()
winter = a[a.index.month.isin([11, 12, 1, 2])]

fig, ax = plt.subplots(figsize=(11, 4.6))
ax.plot(a.pm_today.asfreq("D"), color=BLUE, lw=1)
ax.set_ylabel(UNIT); ax.set_ylim(0)
save(fig, "1_svi_dani.png", "Svake zime zagađenje naglo skoči", "Dnevni prosjek, američka ambasada u Sarajevu. Prekid linije znači da nema mjerenja.")

fig, ax = plt.subplots(figsize=(9, 4.6))
m = a.pm_today.groupby(a.index.month).mean()
bars(ax, ["jan", "feb", "mar", "apr", "maj", "jun", "jul", "aug", "sep", "okt", "nov", "dec"], m)
ax.set_ylabel(UNIT)
save(fig, "2_mjeseci.png", "Januar i decembar su najgori", "Prosječan dan po mjesecima, 2018–2026.")

fig, ax = plt.subplots(figsize=(9, 4.6))
for name, months, c in (("zima (nov–feb)", [11, 12, 1, 2], BLUE), ("ljeto (jun–aug)", [6, 7, 8], ORANGE)):
    h = hours[hours.index.month.isin(months)]
    h = h.groupby(h.index.hour).mean()
    ax.plot(h, color=c, lw=2, label=name)
    ax.annotate(name, (23, h.iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK)
ax.set_xticks(range(0, 24, 3), [f"{x}h" for x in range(0, 24, 3)]); ax.set_ylim(0); ax.set_ylabel(UNIT)
save(fig, "3_sati.png", "Zimi je najgore navečer", "Prosječna vrijednost po satu, lokalno vrijeme.")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
low5 = ["najmanje", "", "srednje", "", "najviše"]
for ax, col, t in zip(axes, ("inversion_d1", "wind_d1"), ("Inverzija (toplije na planini)", "Vjetar")):
    bars(ax, range(5), winter.groupby(pd.qcut(winter[col], 5), observed=True).target_d1.mean())
    ax.set_xticks(range(5), low5); ax.set_title(t, loc="left", fontsize=12)
r = winter.groupby(pd.cut(winter.rain_d1, [-1, 1, 5, 999]), observed=True).target_d1.mean()
bars(axes[2], ["do 1 mm", "1–5 mm", "preko 5 mm"], r)
axes[2].set_title("Padavine", loc="left", fontsize=12); axes[0].set_ylabel(UNIT)
save(fig, "4_vrijeme.png", "Inverzija diže zagađenje, a vjetar i padavine čiste zrak", "Zimski dani (nov–feb). Za inverziju i vjetar dani su podijeljeni u pet jednakih grupa, od najmanje do najviše.")

t = f[f.index.month.isin([10, 11, 12, 1, 2, 3])]
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, (name, c) in enumerate((("isto kao danas", BLUE), ("CAMS", ORANGE))):
    e = []
    for k in (1, 2, 3):
        d = t[["pm_today", f"cams_d{k}", f"target_d{k}"]].dropna()
        e.append((d[f"target_d{k}"] - (d.pm_today if i == 0 else d[f"cams_d{k}"])).abs().mean())
    b = ax.bar([x + (i - 0.5) * 0.36 for x in range(3)], e, width=0.34, color=c, label=name)
    ax.bar_label(b, fmt="%.1f", padding=3, color=INK)
ax.set_xticks(range(3), ["sutra", "prekosutra", "za 3 dana"]); ax.set_ylabel("prosječna greška (µg/m³)")
ax.legend(frameon=False, loc="upper left", ncols=2, labelcolor=MUTED); ax.set_ylim(0, 31)
save(fig, "5_rezultat_za_pobijediti.png", "Ovo model mora pobijediti", "Prosječna greška, oktobar–mart, od oktobra 2025. do danas. Manje je bolje.")
