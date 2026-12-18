"""SQLite storage: saved students, advisor notes and scored classes stay after the app closes."""
import json, os, sqlite3
from datetime import datetime

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "advisor.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL, label TEXT NOT NULL,
  inputs TEXT NOT NULL, pred REAL, lo REAL, hi REAL, pred_no REAL);
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
  created TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS classes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL, name TEXT NOT NULL, threshold REAL NOT NULL);
CREATE TABLE IF NOT EXISTS class_rows (
  id INTEGER PRIMARY KEY AUTOINCREMENT, class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
  ref TEXT, inputs TEXT NOT NULL, pred REAL, lo REAL, hi REAL, flag TEXT);
"""


def conn():
    c = sqlite3.connect(PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def init():
    with conn() as c:
        c.executescript(SCHEMA)


def now(): return datetime.now().strftime("%Y-%m-%d %H:%M")


def save_student(label, inputs, r):
    with conn() as c:
        cur = c.execute("INSERT INTO students(created,label,inputs,pred,lo,hi,pred_no) VALUES (?,?,?,?,?,?,?)",
                        (now(), label, json.dumps(inputs), r["pred"], r["lo"], r["hi"], r["pred_no"]))
        return cur.lastrowid


def students(limit=None):
    q = "SELECT s.*, (SELECT COUNT(*) FROM notes n WHERE n.student_id=s.id) AS n_notes FROM students s ORDER BY s.id DESC"
    with conn() as c:
        return c.execute(q + (f" LIMIT {int(limit)}" if limit else "")).fetchall()


def student(sid):
    with conn() as c:
        s = c.execute("SELECT * FROM students WHERE id=?", (sid,)).fetchone()
        n = c.execute("SELECT * FROM notes WHERE student_id=? ORDER BY id DESC", (sid,)).fetchall()
    return s, n


def add_note(sid, body):
    with conn() as c:
        c.execute("INSERT INTO notes(student_id,created,body) VALUES (?,?,?)", (sid, now(), body))


def delete_student(sid):
    with conn() as c:
        c.execute("DELETE FROM students WHERE id=?", (sid,))


def save_class(name, threshold, rows):
    with conn() as c:
        cid = c.execute("INSERT INTO classes(created,name,threshold) VALUES (?,?,?)", (now(), name, threshold)).lastrowid
        c.executemany("INSERT INTO class_rows(class_id,ref,inputs,pred,lo,hi,flag) VALUES (?,?,?,?,?,?,?)",
                      [(cid, r["ref"], json.dumps(r["inputs"]), r["pred"], r["lo"], r["hi"], r["flag"]) for r in rows])
        return cid


def classes():
    q = """SELECT c.*, COUNT(r.id) AS n, SUM(r.flag='Review') AS n_review, SUM(r.flag='Borderline') AS n_border
           FROM classes c LEFT JOIN class_rows r ON r.class_id=c.id GROUP BY c.id ORDER BY c.id DESC"""
    with conn() as c:
        return c.execute(q).fetchall()


def class_detail(cid):
    with conn() as c:
        k = c.execute("SELECT * FROM classes WHERE id=?", (cid,)).fetchone()
        rows = c.execute("SELECT * FROM class_rows WHERE class_id=? ORDER BY pred", (cid,)).fetchall()
    return k, rows


def delete_class(cid):
    with conn() as c:
        c.execute("DELETE FROM classes WHERE id=?", (cid,))
