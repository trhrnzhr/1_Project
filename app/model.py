"""The prediction engine behind the prototype.

It trains the two final CatBoost models with exactly the settings used in the
notebook (Sections 7, 8 and 15), the first time the app starts, and keeps them
in app/model_cache/ so later starts are instant.
"""
import json, os
import numpy as np, pandas as pd
import joblib
from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from catboost import CatBoostRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "ai_student_impact_dataset.csv")
CACHE = os.path.join(HERE, "model_cache")
SEED = 2026
BEST = dict(learning_rate=0.03, depth=4, iterations=900, l2_leaf_reg=3)   # tuned in notebook Section 7
TARGET = "Post_Semester_GPA"
CATS = ["Major_Category", "Year_of_Study", "Institutional_Policy", "Primary_Use_Case", "Prompt_Engineering_Skill"]
FEATS_NO = ["Pre_Semester_GPA", "Major_Category", "Year_of_Study", "Traditional_Study_Hours", "Institutional_Policy"]
GENAI = ["Weekly_GenAI_Hours", "Primary_Use_Case", "Prompt_Engineering_Skill", "Tool_Diversity",
         "Paid_Subscription", "Perceived_AI_Dependency"]
FEATS_WITH = FEATS_NO + GENAI
NUMS = ["Pre_Semester_GPA", "Traditional_Study_Hours", "Weekly_GenAI_Hours", "Tool_Diversity",
        "Paid_Subscription", "Perceived_AI_Dependency"]
EDGES = [1.0, 2.5, 3.0, 3.3, 3.6, 3.8, 4.0001]
LABELS = {"Pre_Semester_GPA": "Prior GPA", "Major_Category": "Major", "Year_of_Study": "Year of study",
          "Institutional_Policy": "University AI policy", "Traditional_Study_Hours": "Study hours",
          "Weekly_GenAI_Hours": "GenAI hours", "Primary_Use_Case": "Main use of GenAI",
          "Prompt_Engineering_Skill": "Prompt skill", "Tool_Diversity": "Number of AI tools",
          "Paid_Subscription": "Paid AI plan", "Perceived_AI_Dependency": "AI dependency"}


def _pipe(feats):
    cats = [c for c in feats if c in CATS]; nums = [c for c in feats if c not in CATS]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats), ("num", "passthrough", nums)])
    return Pipeline([("pre", pre), ("model", CatBoostRegressor(verbose=0, random_seed=SEED, thread_count=-1,
                                                                 allow_writing_files=False, **BEST))])


def _band(p): return np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)


def _band_quantiles(feats, X, y):
    oof = np.zeros(len(X))
    for tr, va in KFold(n_splits=5, shuffle=True, random_state=SEED).split(X):
        m = _pipe(feats).fit(X.iloc[tr][feats], y.iloc[tr])
        oof[va] = np.clip(m.predict(X.iloc[va][feats]), 1, 4)
    res = y.values - oof; b = _band(oof)
    return {int(k): [float(np.quantile(res[b == k], 0.05)), float(np.quantile(res[b == k], 0.95))]
            for k in range(len(EDGES) - 1)}


def _train():
    print("First start: training the two CatBoost models and their prediction ranges (about a minute)...")
    df = pd.read_csv(DATA); df["Paid_Subscription"] = df["Paid_Subscription"].astype(int)
    dev, hold = train_test_split(df, test_size=0.2, random_state=SEED)       # same split as the notebook
    X, y = dev.drop(columns=[TARGET]), dev[TARGET]
    with_m = _pipe(FEATS_WITH).fit(X[FEATS_WITH], y)
    no_m = _pipe(FEATS_NO).fit(X[FEATS_NO], y)
    pi = permutation_importance(with_m, hold[FEATS_WITH], hold[TARGET], scoring="neg_root_mean_squared_error",
                                n_repeats=10, random_state=SEED)
    meta = {
        "categories": {c: sorted(dev[c].astype(str).unique().tolist()) for c in CATS},
        "ranges": {c: [float(dev[c].min()), float(dev[c].max())] for c in NUMS},
        "reference": {**{c: float(dev[c].median()) for c in NUMS}, **{c: str(dev[c].mode().iloc[0]) for c in CATS}},
        "q_with": _band_quantiles(FEATS_WITH, X, y), "q_no": _band_quantiles(FEATS_NO, X, y),
        "importance": sorted([(f, float(m)) for f, m in zip(FEATS_WITH, pi.importances_mean)], key=lambda t: -t[1]),
        "holdout_rmse_with": float(np.sqrt(np.mean((np.clip(with_m.predict(hold[FEATS_WITH]), 1, 4) - hold[TARGET]) ** 2))),
        "holdout_rmse_no": float(np.sqrt(np.mean((np.clip(no_m.predict(hold[FEATS_NO]), 1, 4) - hold[TARGET]) ** 2))),
    }
    os.makedirs(CACHE, exist_ok=True)
    joblib.dump({"with": with_m, "no": no_m}, os.path.join(CACHE, "models.joblib"))
    json.dump(meta, open(os.path.join(CACHE, "meta.json"), "w"), indent=1)
    print(f"Done. Holdout RMSE with GenAI {meta['holdout_rmse_with']:.4f}, without {meta['holdout_rmse_no']:.4f}")


class Predictor:
    def __init__(self):
        if not (os.path.exists(os.path.join(CACHE, "models.joblib")) and os.path.exists(os.path.join(CACHE, "meta.json"))):
            _train()
        m = joblib.load(os.path.join(CACHE, "models.joblib"))
        self.with_m, self.no_m = m["with"], m["no"]
        self.meta = json.load(open(os.path.join(CACHE, "meta.json")))
        self.meta["q_with"] = {int(k): v for k, v in self.meta["q_with"].items()}
        self.meta["q_no"] = {int(k): v for k, v in self.meta["q_no"].items()}

    # ---------- input checking ----------
    def clean(self, raw):
        """Turn form or CSV values into one student's inputs. Returns (inputs, list of problems)."""
        rec, errs = {}, []
        for c in FEATS_WITH:
            v = raw.get(c, "")
            v = "" if v is None else str(v).strip()
            if c in CATS:
                if v not in self.meta["categories"][c]:
                    errs.append(f"{LABELS[c]}: \"{v}\" is not one of {', '.join(self.meta['categories'][c])}")
                rec[c] = v
            elif c == "Paid_Subscription":
                low = v.lower()
                if low in ("1", "true", "yes", "on"): rec[c] = 1
                elif low in ("0", "false", "no", "", "off"): rec[c] = 0
                else: errs.append(f"{LABELS[c]}: \"{v}\" should be yes or no")
            else:
                try: rec[c] = float(v)
                except ValueError: errs.append(f"{LABELS[c]}: \"{v}\" is not a number"); rec[c] = None
        g = rec.get("Pre_Semester_GPA")
        if g is not None and not (1.0 <= g <= 4.0):
            errs.append("Prior GPA must be between 1.0 and 4.0")
        return rec, errs

    # ---------- prediction ----------
    def _interval(self, p, q):
        lo, hi = q[int(_band(np.array([p]))[0])]
        return float(np.clip(p + lo, 1, 4)), float(np.clip(p + hi, 1, 4))

    def predict_many(self, recs):
        df = pd.DataFrame(recs)
        pw = np.clip(self.with_m.predict(df[FEATS_WITH]), 1, 4)
        pn = np.clip(self.no_m.predict(df[FEATS_NO]), 1, 4)
        out = []
        for r, a, b in zip(recs, pw, pn):
            lo, hi = self._interval(float(a), self.meta["q_with"])
            out.append({"pred": float(a), "lo": lo, "hi": hi, "pred_no": float(b), "prior": r["Pre_Semester_GPA"]})
        return out

    def explain(self, rec):
        """Full result for one student, with the inputs that move the prediction most."""
        base = self.predict_many([rec])[0]
        swapped = []
        for c in FEATS_WITH:
            q = dict(rec); q[c] = self.meta["reference"][c]; swapped.append(q)
        alts = np.clip(self.with_m.predict(pd.DataFrame(swapped)[FEATS_WITH]), 1, 4)
        drivers = sorted([{"name": LABELS[c], "effect": base["pred"] - float(a)} for c, a in zip(FEATS_WITH, alts)],
                         key=lambda d: -abs(d["effect"]))[:6]
        warnings = []
        rg = self.meta["ranges"]
        for c in ("Pre_Semester_GPA", "Traditional_Study_Hours", "Weekly_GenAI_Hours"):
            if rec[c] < rg[c][0] - 1e-9 or rec[c] > rg[c][1] + 1e-9:
                warnings.append(f"{LABELS[c]} {rec[c]:g} is outside what the model learned from "
                                f"({rg[c][0]:g} to {rg[c][1]:g}). Treat this result with extra care.")
        if base["pred"] >= 3.8:
            warnings.append("Near 4.0 the model tends to predict too low (about 0.07 GPA points at exactly 4.0), "
                            "and the range is narrower because GPA cannot go above 4.0.")
        return {**base, "drivers": drivers, "warnings": warnings}
