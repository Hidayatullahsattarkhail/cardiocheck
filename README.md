# CardioCheck: Heart Disease Risk Screening Assistant

Machine Learning, Assignment 3 / CCP Project (BS AI F24 Red)

## What is in this folder

| Item | What it is |
|---|---|
| `train_models.py` | Steps 1 to 5: preprocessing, 5 models, cross-validation, GridSearchCV, evaluation, plots |
| `app.py` | Step 6: the Streamlit web app (with the threshold slider bonus) |
| `data/processed.cleveland.data` | UCI Heart Disease dataset, Cleveland subset (303 patients) |
| `figures/` | Plots made by `train_models.py` |
| `screenshots/` | Screenshots of the running app and of the code |
| `report/` | The report (Word file and PDF) |
| `results_output.txt` | Text output of the last training run |

## Online demo

Add your streamlit.app link here after deploying.

## How to run

```
pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

`train_models.py` prints every table, saves the plots in `figures/` and saves the
trained models in `model/`. If `model/` is missing, `app.py` trains the models
by itself the first time it starts.

This tool is for education only and is not a medical diagnosis.
