# Explainable prediction of post-semester GPA from generative AI usage habits

CSC649 Special Topics in Computer Science · UiTM Cawangan Perak Kampus Tapah · Group SynapseSisters (A4CDCS2305C)
Nur Athirah binti Izhari · Nur Aina Nabila binti Zainorden · Nurshazani binti Saidin · Yasmin Damia binti Badrul Hisham
Lecturer: Ts. Dr. Zaaba bin Ahmad

**Research question:** do generative AI (GenAI) usage habits add predictive value for a student's post-semester GPA beyond prior GPA?

## Main results (locked holdout of 10,000 students)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Existing public notebook (Linear Regression) | 0.1704 | 0.1296 | 0.881 |
| Baseline: prior GPA only | 0.1850 | 0.1418 | 0.860 |
| CatBoost without GenAI variables | 0.1624 | 0.1240 | 0.892 |
| **CatBoost with GenAI variables (final)** | **0.1415** | **0.1105** | **0.918** |

- GenAI variables lower RMSE by **12.9%** (same model, same tuning, same split) and the gain holds in 5 of 5 robustness splits.
- What students use GenAI for and how well they prompt carry most of the gain; perceived AI dependency adds nothing.
- Band-specific 90% prediction ranges cover 90.4% of holdout outcomes.
- Results are predictive associations in a probably simulated dataset, not causes in real students.

## Repository layout

| Folder | Contents |
|---|---|
| `notebook/` | `CSC649_GPA_GenAI_Final.ipynb`: the full pipeline and all experiments, with saved outputs |
| `data/` | The dataset and its source |
| `app/` | The prototype: a Flask web app with a SQLite database (run `app/app.py`) |
| `report/` | The project report (Word) |
| `usability/` | Usability test kit and SUS scoring sheet |

## Run the notebook

**Google Colab:** upload `notebook/CSC649_GPA_GenAI_Final.ipynb`, upload `data/ai_student_impact_dataset.csv` into the Colab Files panel, then choose Runtime > Run all (several minutes).

**Locally:** `pip install -r requirements.txt`, then open the notebook from the `notebook/` folder; it finds the CSV in `../data/` by itself.

Do not change the seed (2026) or the holdout split: every reported number depends on them.

## Run the prototype (PyCharm)

1. Open this folder in PyCharm (File > Open).
2. Make a virtual environment when PyCharm offers one, then in its Terminal run `pip install -r requirements.txt`.
3. Right-click `app/app.py` and choose **Run**. The first start trains the two CatBoost models with the notebook's settings (about a minute) and keeps them in `app/model_cache/`; later starts are instant.
4. Open http://127.0.0.1:5000 in a browser.

Without PyCharm: `python app/app.py` from this folder.

The app has five pages (top menu):
- **Dashboard**: saved students and classes at a glance.
- **Predict**: one student's predicted GPA with its 90% range, the same student without the GenAI variables, and what moves the prediction. Save it with an advisor note.
- **Students**: saved records with their notes, kept in `app/advisor.db` (SQLite) after the app closes.
- **Classes**: upload or paste a CSV of students, set a GPA threshold, get Review and Borderline labels, download the results.
- **Model results**: the test results and limits behind the model.

## Test the prototype

```bash
python app/test_app.py
```
It checks that the app's models reproduce the notebook's holdout RMSE (0.1415 with GenAI, 0.1624 without), that about 90% of holdout outcomes fall inside the app's ranges, and that every page, the API, saving and reading back work.

## Limitations

The dataset is probably simulated, the timing of the habit columns is undocumented, about 1 in 10 GPAs sit at the 4.0 ceiling, and all results are associations. TabPFN is provided as an optional notebook cell (needs a GPU) and was not run.
