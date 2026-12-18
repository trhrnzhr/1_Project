"""Checks the prototype end to end. Run:  python app/test_app.py

1. The app's models give the notebook's holdout RMSE (0.1415 with GenAI, 0.1624 without).
2. About 90% of holdout outcomes fall inside the app's 90% ranges.
3. Every page and the prediction API work, and data is saved and read back.
"""
import os, tempfile
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

import db
db.PATH = os.path.join(tempfile.mkdtemp(), "test.db")      # never touch the real advisor.db
import app as appmod
from model import DATA, SEED, TARGET, FEATS_WITH

P = appmod.P
df = pd.read_csv(DATA); df["Paid_Subscription"] = df["Paid_Subscription"].astype(int)
_, hold = train_test_split(df, test_size=0.2, random_state=SEED)
recs = hold[FEATS_WITH].to_dict("records")
out = P.predict_many(recs); y = hold[TARGET].values
pw = np.array([o["pred"] for o in out]); pn = np.array([o["pred_no"] for o in out])
lo = np.array([o["lo"] for o in out]); hi = np.array([o["hi"] for o in out])
r_with, r_no = np.sqrt(np.mean((pw - y) ** 2)), np.sqrt(np.mean((pn - y) ** 2))
cov = np.mean((y >= lo) & (y <= hi))
print(f"holdout RMSE with GenAI {r_with:.4f} (notebook 0.1415), without {r_no:.4f} (notebook 0.1624), range coverage {cov:.3f}")
assert round(r_with, 4) == 0.1415 and round(r_no, 4) == 0.1624 and 0.88 < cov < 0.92

c = appmod.app.test_client()
for url in ["/", "/predict", "/predict?example=top", "/students", "/classes", "/evidence"]:
    assert c.get(url).status_code == 200, url
r = c.post("/api/predict", json=appmod.EXAMPLES["heavy"][1]); assert r.status_code == 200 and "drivers" in r.get_json()
assert c.post("/api/predict", json={"Pre_Semester_GPA": "9"}).status_code == 400
form = {k: str(v) for k, v in appmod.EXAMPLES["steady"][1].items()}; form.update(label="Test student", note="First note")
r = c.post("/students", data=form); assert r.status_code == 302
sid = int(r.headers["Location"].rstrip("/").split("/")[-1])
assert b"First note" in c.get(f"/students/{sid}").data
sample = open(os.path.join(os.path.dirname(__file__), "sample_students.csv")).read()
r = c.post("/classes", data={"csvtext": sample, "name": "Test class", "threshold": "3.0"}); assert r.status_code == 302
cid = int(r.headers["Location"].rstrip("/").split("/")[-1])
assert b"Test class" in c.get(f"/classes/{cid}").data and c.get(f"/classes/{cid}.csv").data.count(b"\n") == 13
print("pages, API, saving and reading back: all passed")
