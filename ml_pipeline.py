"""
Smart Rain Protection - Part II: data analysis and machine learning.
Dataset: "Rain in Australia" (weatherAUS.csv), daily observations of the Australian
Bureau of Meteorology (BOM), 2007-11-01 .. 2017-06-25, 49 stations.
Task: binary classification of RainTomorrow (Yes/No) from sensor-like daily features.
Run:  python ml_pipeline.py      (expects weatherAUS.csv in the same folder)
"""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, precision_recall_curve,
                             roc_curve)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
import os
os.makedirs("figs", exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
C_NO, C_YES = "#4C78A8", "#E45756"

# ------------------------------------------------------------------ 1. load
raw = pd.read_csv("weatherAUS.csv", parse_dates=["Date"])
R = {"n_raw_rows": int(len(raw)), "n_cols": int(raw.shape[1]),
     "n_stations": int(raw.Location.nunique()),
     "date_min": str(raw.Date.min().date()), "date_max": str(raw.Date.max().date())}

# ------------------------------------------------------------------ 2. quality checks
R["duplicates_date_location"] = int(raw.duplicated(["Date", "Location"]).sum())
R["missing_target"] = int(raw.RainTomorrow.isna().sum())
miss = raw.isna().mean().sort_values(ascending=False) * 100
R["missing_pct"] = {k: round(float(v), 1) for k, v in miss.items()}
rng = {"Humidity9am": (0, 100), "Humidity3pm": (0, 100), "Pressure9am": (900, 1100),
       "Pressure3pm": (900, 1100), "Temp9am": (-15, 50), "Temp3pm": (-15, 50),
       "MinTemp": (-15, 50), "MaxTemp": (-15, 55), "WindSpeed9am": (0, 150),
       "WindSpeed3pm": (0, 150), "WindGustSpeed": (0, 200), "Rainfall": (0, 500)}
R["out_of_range"] = {c: int(((raw[c] < lo) | (raw[c] > hi)).sum()) for c, (lo, hi) in rng.items()}

df = raw.dropna(subset=["RainTomorrow"]).copy()
df["y"] = (df.RainTomorrow == "Yes").astype(int)
df = df.sort_values(["Date", "Location"]).reset_index(drop=True)
R["n_labeled"] = int(len(df))
R["pos_rate_all"] = round(float(df.y.mean()) * 100, 1)

# ------------------------------------------------------------------ 3. features
BASE = ["MinTemp", "MaxTemp", "Temp9am", "Temp3pm", "Humidity9am", "Humidity3pm",
        "Pressure9am", "Pressure3pm", "WindSpeed9am", "WindSpeed3pm", "WindGustSpeed", "Rainfall"]
df["dPressure"] = df.Pressure3pm - df.Pressure9am
df["dHumidity"] = df.Humidity3pm - df.Humidity9am
df["dTemp"] = df.Temp3pm - df.Temp9am
df["TempRange"] = df.MaxTemp - df.MinTemp
df["Rainfall_log"] = np.log1p(df.Rainfall.clip(lower=0))
m = df.Date.dt.month
df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
FEATS = [c for c in BASE if c != "Rainfall"] + ["Rainfall_log", "dPressure", "dHumidity",
                                                 "dTemp", "TempRange", "month_sin", "month_cos"]
R["features"] = FEATS
R["dropped"] = {"Evaporation": R["missing_pct"]["Evaporation"], "Sunshine": R["missing_pct"]["Sunshine"],
                "Cloud9am": R["missing_pct"]["Cloud9am"], "Cloud3pm": R["missing_pct"]["Cloud3pm"]}

# ------------------------------------------------------------------ 4. chronological split
train = df[df.Date < "2015-01-01"]
val = df[(df.Date >= "2015-01-01") & (df.Date < "2016-01-01")]
test = df[df.Date >= "2016-01-01"]
trval = pd.concat([train, val])
R["split"] = {k: {"n": int(len(d)), "pos_pct": round(float(d.y.mean()) * 100, 1),
                  "from": str(d.Date.min().date()), "to": str(d.Date.max().date())}
              for k, d in [("train", train), ("val", val), ("test", test)]}
Xtr, ytr, Xva, yva, Xte, yte = (train[FEATS], train.y, val[FEATS], val.y, test[FEATS], test.y)
Xtv, ytv = trval[FEATS], trval.y


def metrics(y, p, proba=None):
    d = dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
             recall=recall_score(y, p), f1=f1_score(y, p))
    if proba is not None:
        d["roc_auc"] = roc_auc_score(y, proba)
    return {k: round(float(v), 4) for k, v in d.items()}


def make(name, **kw):
    imp = SimpleImputer(strategy="median", add_indicator=False)   # fitted on training data only
    if name == "LogReg":
        return Pipeline([("imp", imp), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED, **kw))])
    if name == "RandomForest":
        return Pipeline([("imp", imp), ("clf", RandomForestClassifier(
            n_estimators=60, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED, **kw))])
    if name == "HistGB":
        return Pipeline([("imp", imp), ("clf", HistGradientBoostingClassifier(
            max_iter=200, class_weight="balanced", random_state=SEED, **kw))])


GRIDS = {"LogReg": [dict(C=c) for c in (0.1, 1, 10)],
         "RandomForest": [dict(max_depth=8, min_samples_leaf=20), dict(max_depth=12, min_samples_leaf=20), dict(max_depth=16, min_samples_leaf=10)],
         "HistGB": [dict(learning_rate=lr, max_leaf_nodes=n) for lr in (0.05, 0.1) for n in (15, 31)]}

# ------------------------------------------------------------------ 5. tuning on validation, final test
R["tuning"], R["test"], R["best_params"] = {}, {}, {}
fitted, probas = {}, {}
for name, grid in GRIDS.items():
    best, bf1 = None, -1
    rows = []
    for g in grid:
        mdl = make(name, **g).fit(Xtr, ytr)
        f1 = f1_score(yva, mdl.predict(Xva))
        rows.append({"params": {k: (None if v is None else v) for k, v in g.items()}, "val_f1": round(float(f1), 4)})
        if f1 > bf1:
            best, bf1 = g, f1
    R["tuning"][name] = rows
    R["best_params"][name] = best
    final = make(name, **best).fit(Xtv, ytv)          # refit on train+validation (all before 2016)
    pr = final.predict_proba(Xte)[:, 1]
    pred = (pr >= 0.5).astype(int)
    fitted[name], probas[name] = final, pr
    R["test"][name] = metrics(yte, pred, pr)
    R["test"][name]["cm"] = confusion_matrix(yte, pred).tolist()

# baselines
dummy = DummyClassifier(strategy="most_frequent").fit(Xtv, ytv)
pd_ = dummy.predict(Xte)
R["test"]["Baseline: always No"] = metrics(yte, pd_)
R["test"]["Baseline: always No"]["cm"] = confusion_matrix(yte, pd_).tolist()
pers = (test.Rainfall.fillna(0) > 1).astype(int)       # persistence: rain today -> rain tomorrow
R["test"]["Baseline: persistence"] = metrics(yte, pers)
R["test"]["Baseline: persistence"]["cm"] = confusion_matrix(yte, pers).tolist()

best_name = max(["LogReg", "RandomForest", "HistGB"], key=lambda n: R["test"][n]["f1"])
R["best_model"] = best_name
bp = probas[best_name]

# ------------------------------------------------------------------ 6. threshold policies (chosen on validation)
vm = make(best_name, **R["best_params"][best_name]).fit(Xtr, ytr)
vp = vm.predict_proba(Xva)[:, 1]
prc, rcl, thr = precision_recall_curve(yva, vp)
f1s = 2 * prc[:-1] * rcl[:-1] / (prc[:-1] + rcl[:-1] + 1e-9)
t_f1 = float(thr[np.argmax(f1s)])
ok = np.where(rcl[:-1] >= 0.80)[0]
t_rec = float(thr[ok[-1]]) if len(ok) else 0.3
R["policies"] = {}
for nm, t in [("Default (0.50)", 0.5), ("F1-optimal on validation", t_f1), ("High-recall (val recall >= 0.80)", t_rec)]:
    pred = (bp >= t).astype(int)
    d = metrics(yte, pred, bp)
    d["threshold"] = round(t, 3)
    d["cm"] = confusion_matrix(yte, pred).tolist()
    R["policies"][nm] = d

# ------------------------------------------------------------------ 7. error analysis (best model, thr 0.5)
te = test.copy()
te["p"], te["pred"] = bp, (bp >= 0.5).astype(int)
te["FN"] = ((te.y == 1) & (te.pred == 0))
te["FP"] = ((te.y == 0) & (te.pred == 1))
R["err_total"] = {"FN": int(te.FN.sum()), "FP": int(te.FP.sum()), "n": int(len(te))}
mon = te.groupby(te.Date.dt.month).apply(lambda g: pd.Series({
    "n": len(g), "fn_rate": g.FN.sum() / max((g.y == 1).sum(), 1), "fp_rate": g.FP.sum() / max((g.y == 0).sum(), 1)}))
R["err_month"] = {int(k): {kk: round(float(vv), 3) for kk, vv in v.items()} for k, v in mon.iterrows()}
bins = pd.cut(te.Humidity3pm, [-1, 30, 50, 70, 100], labels=["<=30%", "31-50%", "51-70%", ">70%"])
hb = te.groupby(bins).apply(lambda g: pd.Series({"n": len(g), "rain_pct": g.y.mean() * 100,
                                                  "fn": int(g.FN.sum()), "fp": int(g.FP.sum())}))
R["err_hum"] = {str(k): {kk: round(float(vv), 1) for kk, vv in v.items()} for k, v in hb.iterrows()}
loc = te.groupby("Location").apply(lambda g: pd.Series({"n": len(g), "pos": int(g.y.sum()),
                                                         "recall": ((g.pred == 1) & (g.y == 1)).sum() / max(g.y.sum(), 1)}))
loc = loc[loc.pos >= 30].sort_values("recall")
R["err_loc_worst"] = {k: {"pos": int(v.pos), "recall": round(float(v.recall), 3)} for k, v in loc.head(5).iterrows()}
R["err_loc_best"] = {k: {"pos": int(v.pos), "recall": round(float(v.recall), 3)} for k, v in loc.tail(3).iterrows()}
fn = te[te.FN]
R["fn_profile"] = {"median_hum3pm_fn": float(fn.Humidity3pm.median()),
                   "median_hum3pm_tp": float(te[(te.y == 1) & (te.pred == 1)].Humidity3pm.median()),
                   "pct_fn_dry_today": round(float((fn.Rainfall.fillna(0) <= 1).mean()) * 100, 1),
                   "median_prob_fn": round(float(fn.p.median()), 3)}
sub = test.sample(min(20000, len(test)), random_state=SEED)
pi = permutation_importance(fitted[best_name], sub[FEATS], sub.y, scoring="f1", n_repeats=3,
                            random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
R["perm_importance"] = {k: round(float(v), 4) for k, v in imp.items()}

# ------------------------------------------------------------------ 8. figures
# 8.1 class balance + missing values
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
vc = df.RainTomorrow.value_counts()
ax[0].bar(["No rain", "Rain"], [vc["No"], vc["Yes"]], color=[C_NO, C_YES])
for i, v in enumerate([vc["No"], vc["Yes"]]):
    ax[0].text(i, v, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
ax[0].set_title("Target: RainTomorrow"); ax[0].set_ylabel("Days"); ax[0].set_ylim(0, vc.max() * 1.2)
mm = miss.head(10)[::-1]
ax[1].barh(mm.index, mm.values, color="#7F7F7F")
ax[1].set_title("Missing values, top 10 columns (%)"); ax[1].set_xlabel("%")
plt.tight_layout(); plt.savefig("figs/fig_target_missing.png", dpi=170); plt.close()

# 8.2 distributions by class
fig, ax = plt.subplots(2, 3, figsize=(9.5, 5.2))
for a, c in zip(ax.ravel(), ["Humidity3pm", "Humidity9am", "Pressure3pm", "dPressure", "Temp3pm", "WindGustSpeed"]):
    for lab, col, nm in [(0, C_NO, "No rain"), (1, C_YES, "Rain")]:
        s = df.loc[df.y == lab, c].dropna()
        a.hist(s, bins=40, alpha=0.55, color=col, density=True, label=nm)
    a.set_title(c); a.set_yticks([])
ax[0, 0].legend(fontsize=8)
plt.suptitle("Feature distributions for next-day rain vs no rain (density)", y=1.0)
plt.tight_layout(); plt.savefig("figs/fig_distributions.png", dpi=170); plt.close()

# 8.3 boxplots
fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.2))
for a, c in zip(ax, ["Humidity3pm", "Pressure3pm", "Temp3pm"]):
    sns.boxplot(data=df, x="RainTomorrow", y=c, hue="RainTomorrow", palette={"No": C_NO, "Yes": C_YES},
                legend=False, ax=a, fliersize=1.5)
    a.set_xlabel("")
plt.tight_layout(); plt.savefig("figs/fig_boxplots.png", dpi=170); plt.close()

# 8.4 seasonality
mon_rate = df.groupby(df.Date.dt.month).y.mean() * 100
fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.bar(mon_rate.index, mon_rate.values, color="#4C78A8")
ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("% days before a rainy day")
ax.set_title("Share of days with rain on the following day, by month (all stations)")
plt.tight_layout(); plt.savefig("figs/fig_seasonality.png", dpi=170); plt.close()

# 8.5 correlation heatmap
cc = df[FEATS + ["y"]].rename(columns={"y": "RainTomorrow"}).corr()
fig, ax = plt.subplots(figsize=(8.4, 7.0))
sns.heatmap(cc, annot=True, fmt=".2f", annot_kws={"size": 6.5}, cmap="coolwarm", center=0,
            linewidths=.3, cbar_kws={"shrink": .75}, ax=ax)
ax.set_title("Pearson correlation heatmap of features and target")
plt.tight_layout(); plt.savefig("figs/fig_corr_heatmap.png", dpi=170); plt.close()
R["corr_target"] = {k: round(float(v), 3) for k, v in cc["RainTomorrow"].drop("RainTomorrow").sort_values(key=abs, ascending=False).items()}
hi = cc.drop(columns="RainTomorrow").drop(index="RainTomorrow").abs().where(np.triu(np.ones((len(FEATS), len(FEATS))), 1).astype(bool)).stack()
R["corr_high_pairs"] = [(a, b, round(float(cc.loc[a, b]), 2)) for (a, b), v in hi.sort_values(ascending=False).head(6).items()]

# 8.6 example station time series
ex = raw[(raw.Location == "Sydney") & (raw.Date >= "2015-03-01") & (raw.Date < "2015-05-01")]
fig, ax = plt.subplots(2, 1, figsize=(8.5, 4.2), sharex=True)
ax[0].plot(ex.Date, ex.Humidity3pm, color="#4C78A8", label="Humidity 3pm (%)")
ax[0].plot(ex.Date, ex.Temp3pm * 3, color="#F58518", label="Temp 3pm (x3, deg C)", alpha=.7)
ax[0].legend(fontsize=8, ncol=2)
ax[1].bar(ex.Date, ex.Rainfall.fillna(0), color=C_YES); ax[1].set_ylabel("Rainfall (mm)")
ax[0].set_title("Real sensor-like series, Sydney, Mar-Apr 2015")
plt.tight_layout(); plt.savefig("figs/fig_timeseries.png", dpi=170); plt.close()

# 8.7 confusion matrices (3 models)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
for a, nm in zip(ax, ["LogReg", "RandomForest", "HistGB"]):
    cm = np.array(R["test"][nm]["cm"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["No rain", "Rain"], yticklabels=["No rain", "Rain"])
    a.set_title(f"{nm}\nF1={R['test'][nm]['f1']:.3f}"); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("figs/fig_confusion_all.png", dpi=170); plt.close()

# 8.8 metric comparison
mt = pd.DataFrame({k: R["test"][k] for k in ["LogReg", "RandomForest", "HistGB"]}).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
ax = mt.plot(kind="bar", figsize=(7.5, 3.4), rot=0, width=.8, colormap="tab10")
ax.set_ylim(0, 1); ax.set_title("Test-set metric comparison (period 2016-2017)"); ax.legend(ncol=5, fontsize=8, loc="lower center")
plt.tight_layout(); plt.savefig("figs/fig_metrics.png", dpi=170); plt.close()

# 8.9 ROC + PR curves
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for nm in ["LogReg", "RandomForest", "HistGB"]:
    fpr, tpr, _ = roc_curve(yte, probas[nm]); ax[0].plot(fpr, tpr, label=f"{nm} (AUC={R['test'][nm]['roc_auc']:.3f})")
    p_, r_, _ = precision_recall_curve(yte, probas[nm]); ax[1].plot(r_, p_, label=nm)
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC curves"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall curves"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/fig_roc_pr.png", dpi=170); plt.close()

# 8.10 error analysis
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
mo = pd.DataFrame(R["err_month"]).T
ax[0].plot(mo.index, mo.fn_rate * 100, "o-", color=C_YES, label="Missed rain (FN rate)")
ax[0].plot(mo.index, mo.fp_rate * 100, "s-", color=C_NO, label="False alarm (FP rate)")
ax[0].set_xticks(range(1, 13)); ax[0].set_xlabel("Month"); ax[0].set_ylabel("%"); ax[0].legend(fontsize=8)
ax[0].set_title(f"Error rates by month ({best_name})")
ip = imp.head(10)[::-1]
ax[1].barh(ip.index, ip.values, color="#59A14F"); ax[1].set_title("Permutation importance (drop in F1)")
plt.tight_layout(); plt.savefig("figs/fig_errors.png", dpi=170); plt.close()

# 8.11 threshold trade-off (best model on test)
pp, rr, tt = precision_recall_curve(yte, bp)
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(tt, pp[:-1], label="Precision", color=C_NO); ax.plot(tt, rr[:-1], label="Recall", color=C_YES)
for nm, d in R["policies"].items():
    ax.axvline(d["threshold"], ls=":", color="gray")
ax.set_xlabel("Decision threshold on predicted probability"); ax.set_title(f"Precision/recall trade-off ({best_name}, test set)")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/fig_threshold.png", dpi=170); plt.close()


# ---- confidence tiers for the controller (best model, test set)
R["tiers"] = {}
for t in (0.34, 0.5, 0.6, 0.7, 0.8):
    pr_ = (bp >= t).astype(int)
    R["tiers"][str(t)] = {"flagged_pct": round(float(pr_.mean()) * 100, 1),
                          "precision": round(float(precision_score(yte, pr_, zero_division=0)), 3),
                          "recall": round(float(recall_score(yte, pr_)), 3)}

json.dump(R, open("results.json", "w"), indent=1, default=str)
print(json.dumps({k: R[k] for k in ["n_raw_rows", "n_labeled", "pos_rate_all", "split", "best_params", "best_model",
                                     "test", "policies", "err_total", "fn_profile", "err_hum", "err_loc_worst",
                                     "corr_target", "corr_high_pairs", "perm_importance", "out_of_range",
                                     "duplicates_date_location"]}, indent=1, default=str))
