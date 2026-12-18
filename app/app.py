"""GPA prediction explorer: Flask prototype for CSC649 (Group SynapseSisters).

Run it from PyCharm (right-click app.py > Run) or a terminal:  python app/app.py
then open http://127.0.0.1:5000 in a browser.
"""
import csv, io, json, os
from flask import Flask, render_template, request, redirect, url_for, jsonify, Response, flash, abort

import db
from model import Predictor, FEATS_WITH, LABELS

app = Flask(__name__)
app.secret_key = "csc649-synapsesisters-local"    # only signs flash messages on this computer
db.init()
P = Predictor()
M = P.meta

EXAMPLES = {
    "steady": ("Steady, light AI use", {"Pre_Semester_GPA": 3.1, "Major_Category": "Business", "Year_of_Study": "Sophomore",
               "Institutional_Policy": "Allowed_With_Citation", "Traditional_Study_Hours": 12, "Weekly_GenAI_Hours": 4,
               "Primary_Use_Case": "Summarizing_Reading", "Prompt_Engineering_Skill": "Intermediate", "Tool_Diversity": 2,
               "Paid_Subscription": 0, "Perceived_AI_Dependency": 3}),
    "heavy": ("Heavy AI use, little study", {"Pre_Semester_GPA": 2.8, "Major_Category": "STEM", "Year_of_Study": "Junior",
              "Institutional_Policy": "Actively_Encouraged", "Traditional_Study_Hours": 6, "Weekly_GenAI_Hours": 30,
              "Primary_Use_Case": "Direct_Answer_Generation", "Prompt_Engineering_Skill": "Beginner", "Tool_Diversity": 4,
              "Paid_Subscription": 1, "Perceived_AI_Dependency": 8}),
    "top": ("Near the 4.0 ceiling", {"Pre_Semester_GPA": 3.9, "Major_Category": "Medical", "Year_of_Study": "Senior",
            "Institutional_Policy": "Strict_Ban", "Traditional_Study_Hours": 14, "Weekly_GenAI_Hours": 8,
            "Primary_Use_Case": "Summarizing_Reading", "Prompt_Engineering_Skill": "Advanced", "Tool_Diversity": 3,
            "Paid_Subscription": 0, "Perceived_AI_Dependency": 2}),
}


def pretty(v):
    return str(v).replace("_", " ").replace("/", " / ")


@app.template_filter("pretty")
def _pretty(v): return pretty(v)


@app.template_filter("gpa")
def _gpa(v): return f"{v:.2f}"


@app.template_filter("load")
def _load(v): return json.loads(v)


@app.template_filter("signed")
def _signed(v): return ("+" if v >= 0 else "\u2212") + f"{abs(v):.2f}"


YEAR_ORDER = ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"]
CHOICES = {c: (sorted(v, key=lambda y: YEAR_ORDER.index(y) if y in YEAR_ORDER else 99) if c == "Year_of_Study" else v)
           for c, v in M["categories"].items()}


@app.context_processor
def common():
    return {"cats": CHOICES, "labels": LABELS, "examples": EXAMPLES, "nav": request.endpoint}


def flag_for(r, thr):
    if r["pred"] < thr: return "Review"
    if r["lo"] < thr: return "Borderline"
    return "OK"


# ---------------- pages ----------------
@app.route("/")
def home():
    return render_template("home.html", students=db.students(limit=6), classes=db.classes()[:4],
                           n_students=len(db.students()), n_classes=len(db.classes()), meta=M)


@app.route("/predict", methods=["GET"])
def predict_page():
    key = request.args.get("example", "steady")
    start = EXAMPLES.get(key, EXAMPLES["steady"])[1]
    return render_template("predict.html", start=start, ranges=M["ranges"], example=key)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    rec, errs = P.clean(request.get_json(force=True) or {})
    if errs: return jsonify({"errors": errs}), 400
    return jsonify(P.explain(rec))


@app.route("/students", methods=["POST"])
def save_student():
    rec, errs = P.clean(request.form)
    label = request.form.get("label", "").strip()[:80] or "Unnamed student"
    if errs:
        flash("Not saved: " + "; ".join(errs)); return redirect(url_for("predict_page"))
    sid = db.save_student(label, rec, P.explain(rec))
    note = request.form.get("note", "").strip()
    if note: db.add_note(sid, note[:2000])
    return redirect(url_for("student_page", sid=sid))


@app.route("/students")
def students_page():
    return render_template("students.html", students=db.students())


@app.route("/students/<int:sid>", methods=["GET", "POST"])
def student_page(sid):
    s, notes = db.student(sid)
    if not s: abort(404)
    if request.method == "POST":
        body = request.form.get("body", "").strip()
        if body: db.add_note(sid, body[:2000])
        return redirect(url_for("student_page", sid=sid))
    rec = json.loads(s["inputs"])
    return render_template("student.html", s=s, rec=rec, r=P.explain(rec), notes=notes)


@app.route("/students/<int:sid>/delete", methods=["POST"])
def delete_student(sid):
    db.delete_student(sid); flash("Record removed."); return redirect(url_for("students_page"))


@app.route("/classes", methods=["GET", "POST"])
def classes_page():
    if request.method == "POST":
        text = request.form.get("csvtext", "")
        f = request.files.get("csvfile")
        if f and f.filename: text = f.read().decode("utf-8-sig", errors="replace")
        name = request.form.get("name", "").strip()[:80] or "Untitled class"
        try: thr = float(request.form.get("threshold", "2.5"))
        except ValueError: thr = 2.5
        rows = list(csv.DictReader(io.StringIO(text.strip())))
        if not rows:
            flash("Add a header row and at least one student."); return redirect(url_for("classes_page"))
        missing = [c for c in FEATS_WITH if c not in rows[0]]
        if missing:
            flash("Missing columns: " + ", ".join(missing)); return redirect(url_for("classes_page"))
        good, refs, skipped = [], [], []
        for i, row in enumerate(rows, start=2):
            rec, errs = P.clean(row)
            if errs: skipped.append(f"Row {i}: {errs[0]}"); continue
            good.append(rec); refs.append((row.get("Student_ID") or f"Row {i}").strip())
        if not good:
            flash("No valid rows. " + " ".join(skipped[:3])); return redirect(url_for("classes_page"))
        res = P.predict_many(good)
        out = [{"ref": ref, "inputs": rec, **r, "flag": flag_for(r, thr)} for ref, rec, r in zip(refs, good, res)]
        cid = db.save_class(name, thr, out)
        if skipped: flash(f"{len(skipped)} rows skipped. " + " ".join(skipped[:4]))
        return redirect(url_for("class_page", cid=cid))
    sample = open(os.path.join(os.path.dirname(__file__), "sample_students.csv")).read()
    return render_template("classes.html", classes=db.classes(), sample=sample, header="Student_ID," + ",".join(FEATS_WITH))


@app.route("/classes/<int:cid>")
def class_page(cid):
    k, rows = db.class_detail(cid)
    if not k: abort(404)
    return render_template("class.html", k=k, rows=rows, json=json)


@app.route("/classes/<int:cid>.csv")
def class_csv(cid):
    k, rows = db.class_detail(cid)
    if not k: abort(404)
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["Student_ID", "Prior_GPA", "Predicted_GPA", "Range_low", "Range_high", "Flag"])
    for r in rows:
        w.writerow([r["ref"], json.loads(r["inputs"])["Pre_Semester_GPA"], f"{r['pred']:.2f}", f"{r['lo']:.2f}", f"{r['hi']:.2f}", r["flag"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=class_{cid}_predictions.csv"})


@app.route("/classes/<int:cid>/delete", methods=["POST"])
def delete_class(cid):
    db.delete_class(cid); flash("Class removed."); return redirect(url_for("classes_page"))


@app.route("/evidence")
def evidence():
    res = json.load(open(os.path.join(os.path.dirname(__file__), "results.json")))
    return render_template("evidence.html", res=res, meta=M)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
