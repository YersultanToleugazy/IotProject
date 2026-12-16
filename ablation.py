"""Ablation: which sensor sets are needed? Same split/pipeline as ml_pipeline.py (HistGB, best params)."""
import json, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
df = pd.read_csv("weatherAUS.csv", parse_dates=["Date"]).dropna(subset=["RainTomorrow"])
df["y"] = (df.RainTomorrow == "Yes").astype(int)
df["dPressure"] = df.Pressure3pm - df.Pressure9am; df["dHumidity"] = df.Humidity3pm - df.Humidity9am
df["dTemp"] = df.Temp3pm - df.Temp9am; df["TempRange"] = df.MaxTemp - df.MinTemp
df["Rainfall_log"] = np.log1p(df.Rainfall.clip(lower=0))
m = df.Date.dt.month; df["month_sin"], df["month_cos"] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12)
trv, te = df[df.Date < "2016-01-01"], df[df.Date >= "2016-01-01"]
S1 = ["MinTemp","MaxTemp","Temp9am","Temp3pm","Humidity9am","Humidity3pm","Rainfall_log","dHumidity","dTemp","TempRange","month_sin","month_cos"]
S2 = S1 + ["Pressure9am","Pressure3pm","dPressure"]
S3 = S2 + ["WindSpeed9am","WindSpeed3pm","WindGustSpeed"]
out = {}
for nm, F in [("Part I sensors (DHT22 + rain)", S1), ("+ pressure (BMP280)", S2), ("+ wind (anemometer)", S3)]:
    mdl = Pipeline([("i", SimpleImputer(strategy="median")),
                    ("c", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, class_weight="balanced", random_state=42))]).fit(trv[F], trv.y)
    p = mdl.predict_proba(te[F])[:, 1]; pr = (p >= .5).astype(int)
    out[nm] = dict(n_features=len(F), accuracy=accuracy_score(te.y, pr), precision=precision_score(te.y, pr), recall=recall_score(te.y, pr), f1=f1_score(te.y, pr), roc_auc=roc_auc_score(te.y, p))
json.dump(out, open("ablation.json", "w"), indent=1); print(json.dumps(out, indent=1))
