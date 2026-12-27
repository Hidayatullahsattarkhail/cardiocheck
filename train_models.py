"""
CardioCheck: Heart Disease Risk Screening Assistant
Machine Learning - Assignment 3 / CCP Project

train_models.py
---------------
Runs the complete machine learning workflow (Steps 1 to 5 of the brief):

    Step 1  Load, clean and explore the data
    Step 2  Train and compare the algorithms with 5-fold cross-validation
    Step 3  Plot the Random Forest feature importances
    Step 4  Confusion matrix + accuracy, precision, recall, F1 for every model
    Step 5  Choose the best model and save it for the web app (app.py)

Run it with:   python train_models.py
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Newer scikit-learn versions print a harmless notice about SVC(probability=True).
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Settings used everywhere in the project
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "processed.cleveland.data"
FIGURE_DIR = BASE_DIR / "figures"
MODEL_FILE = BASE_DIR / "model" / "cardiocheck_model.joblib"
# The settings GridSearchCV found are saved here, so the web app can reuse
# them instead of repeating the slow search every time it starts.
BEST_PARAMS_FILE = BASE_DIR / "best_rf_params.json"

RANDOM_STATE = 42  # fixed seed so the results are the same on every run
TEST_SIZE = 0.20   # 80% training, 20% testing

# The file has no header row, so we add the 14 column names ourselves.
COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

# Numeric features: a missing value is filled with the median.
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
# Categorical (coded) features: a missing value is filled with the most frequent value.
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
# Order of the columns after preprocessing (numeric first, then categorical).
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CLASS_NAMES = ["No disease", "Disease"]


# --------------------------------------------------------------------------
# Step 1: Data preprocessing
# --------------------------------------------------------------------------
def load_data(path=DATA_FILE):
    """Load the Cleveland file, name the columns and make the target binary."""
    # na_values="?" turns every "?" in the file into NaN (a missing value).
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
    # The target is 0 to 4. 0 = no disease, 1 to 4 = disease, so we make it 0 / 1.
    df["target"] = (df["target"] > 0).astype(int)
    return df


def split_data(df):
    """Split into 80% training and 20% testing, keeping the class balance (stratify)."""
    X = df[FEATURES]
    y = df["target"]
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def build_preprocessor():
    """Imputer + scaler. It lives inside the Pipeline, so it only ever learns
    from training data and the test data never leaks into training."""
    imputer = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("categorical", SimpleImputer(strategy="most_frequent"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("imputer", imputer), ("scaler", StandardScaler())])


def build_pipeline(classifier):
    """Join the preprocessing and one classifier into a single model."""
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("classifier", classifier)])


# --------------------------------------------------------------------------
# Step 2: Algorithm selection
# --------------------------------------------------------------------------
def get_models():
    """The algorithms we compare. The first three are required, SVM and KNN are extras."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }


def cross_validate_models(pipelines, X_train, y_train):
    """5-fold cross-validation on the training set for every model."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, pipeline in pipelines.items():
        accuracy = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="accuracy")
        recall = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="recall")
        f1 = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="f1")
        rows.append({
            "Model": name,
            "CV Accuracy": accuracy.mean(),
            "CV Accuracy Std": accuracy.std(),
            "CV Recall": recall.mean(),
            "CV F1": f1.mean(),
        })
    return pd.DataFrame(rows).set_index("Model")


def tune_random_forest(X_train, y_train):
    """Optional step: search for better Random Forest settings with GridSearchCV."""
    param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 4, 6, 8],
        "classifier__min_samples_leaf": [1, 2, 4],
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
        param_grid,
        cv=folds,
        scoring="f1",  # F1 balances catching sick patients against false alarms
    )
    search.fit(X_train, y_train)
    return search


# --------------------------------------------------------------------------
# Step 4 and 5: Evaluation on the test set
# --------------------------------------------------------------------------
def predict_with_threshold(pipeline, X, threshold=0.5):
    """Return (labels, probabilities). A patient is 'disease' when the
    probability of disease is at or above the threshold."""
    probability = pipeline.predict_proba(X)[:, 1]
    return (probability >= threshold).astype(int), probability


def compute_metrics(y_true, y_pred):
    """The four metrics asked for in the brief, for the 'disease' class."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def evaluate_models(pipelines, X_test, y_test):
    """Test-set metrics and confusion matrix for every trained model."""
    rows, matrices = [], {}
    for name, pipeline in pipelines.items():
        y_pred, _ = predict_with_threshold(pipeline, X_test)
        rows.append({"Model": name, **compute_metrics(y_test, y_pred)})
        matrices[name] = confusion_matrix(y_test, y_pred)
    return pd.DataFrame(rows).set_index("Model"), matrices


def choose_best_model(test_results, cv_results):
    """Pick the model for a SCREENING tool. Missing a sick patient (false
    negative) is the worst mistake, so we rank by recall first, then F1,
    then cross-validated accuracy to break ties. Accuracy alone is not used."""
    ranking = test_results.join(cv_results)
    ranking = ranking.sort_values(["Recall", "F1", "CV Accuracy"], ascending=False)
    return ranking.index[0]


# --------------------------------------------------------------------------
# Plots (saved in the figures/ folder and used in the report)
# --------------------------------------------------------------------------
def plot_class_balance(df):
    counts = df["target"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(CLASS_NAMES, counts.values, color=["#4c9f9a", "#d9655b"])
    ax.bar_label(bars)
    ax.set_ylabel("Number of patients")
    ax.set_title("Class balance of the target")
    save_figure(fig, "01_class_balance.png")


def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation heatmap of all features and the target")
    save_figure(fig, "02_correlation_heatmap.png")


def plot_feature_importance(random_forest_pipeline):
    forest = random_forest_pipeline.named_steps["classifier"]
    importance = pd.Series(forest.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(importance.index, importance.values, color="#4c7fb0")
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest feature importances")
    save_figure(fig, "03_feature_importance.png")
    return importance.sort_values(ascending=False)


def plot_confusion_matrices(matrices):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, (name, matrix) in zip(axes.ravel(), matrices.items()):
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes.ravel()[len(matrices):]:
        ax.axis("off")  # hide any unused panel
    save_figure(fig, "04_confusion_matrices.png")


def plot_model_comparison(test_results):
    ax = test_results.plot(kind="bar", figsize=(9, 4.5), width=0.8, ylim=(0.5, 1.05))
    ax.set_ylabel("Score on the test set")
    ax.set_xlabel("")
    ax.set_title("Model comparison on the test set")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    plt.xticks(rotation=20, ha="right")
    save_figure(ax.get_figure(), "05_model_comparison.png")


def save_figure(fig, filename):
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Run the whole workflow
# --------------------------------------------------------------------------
def train_everything(make_plots=True, verbose=True, reuse_tuning=False):
    """Run Steps 1 to 5 and return everything the web app needs.

    reuse_tuning=True skips the slow GridSearchCV and builds the tuned Random
    Forest from the settings saved in best_rf_params.json (used by the app)."""
    say = print if verbose else (lambda *args, **kwargs: None)

    # ---- Step 1: preprocessing -------------------------------------------
    df = load_data()
    say("\nSTEP 1: DATA PREPROCESSING")
    say("Shape of the data:", df.shape)
    say("\nMissing values in each column:")
    say(df.isnull().sum().to_string())
    say("\nClass balance (0 = no disease, 1 = disease):")
    say(df["target"].value_counts().sort_index().to_string())

    X_train, X_test, y_train, y_test = split_data(df)
    say(f"\nTraining rows: {len(X_train)}   Testing rows: {len(X_test)}")

    if make_plots:
        plot_class_balance(df)
        plot_correlation_heatmap(df)

    # ---- Step 2: cross-validation and tuning ------------------------------
    pipelines = {name: build_pipeline(model) for name, model in get_models().items()}
    cv_results = cross_validate_models(pipelines, X_train, y_train)

    if reuse_tuning and BEST_PARAMS_FILE.exists():
        best_params = json.loads(BEST_PARAMS_FILE.read_text())
    else:
        best_params = tune_random_forest(X_train, y_train).best_params_
    tuned_name = "Random Forest (tuned)"
    tuned_forest = build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE))
    tuned_forest.set_params(**best_params)
    pipelines[tuned_name] = tuned_forest
    cv_results.loc[tuned_name] = cross_validate_models(
        {tuned_name: tuned_forest}, X_train, y_train
    ).loc[tuned_name]

    say("\nSTEP 2: 5-FOLD CROSS-VALIDATION (training set)")
    say(cv_results.round(3).to_string())
    say("\nBest Random Forest settings found by GridSearchCV:")
    say(best_params)

    # ---- Train every model on the full training set -----------------------
    for pipeline in pipelines.values():
        pipeline.fit(X_train, y_train)

    # ---- Step 3: feature importance ---------------------------------------
    importance = pd.Series(
        pipelines["Random Forest"].named_steps["classifier"].feature_importances_,
        index=FEATURES,
    ).sort_values(ascending=False)
    if make_plots:
        plot_feature_importance(pipelines["Random Forest"])
    say("\nSTEP 3: RANDOM FOREST FEATURE IMPORTANCES")
    say(importance.round(3).to_string())

    # ---- Step 4 and 5: evaluation and choosing the best model -------------
    test_results, matrices = evaluate_models(pipelines, X_test, y_test)
    best_name = choose_best_model(test_results, cv_results)
    if make_plots:
        plot_confusion_matrices(matrices)
        plot_model_comparison(test_results)

    say("\nSTEP 4 and 5: TEST SET RESULTS")
    say(test_results.round(3).to_string())
    for name, matrix in matrices.items():
        tn, fp, fn, tp = matrix.ravel()
        say(f"{name:24s} TN={tn:2d}  FP={fp:2d}  FN={fn:2d}  TP={tp:2d}")
    say(f"\nBest model for screening: {best_name}")

    return {
        "pipelines": pipelines,
        "best_name": best_name,
        "cv_results": cv_results,
        "test_results": test_results,
        "confusion_matrices": matrices,
        "feature_importance": importance,
        "best_params": best_params,
        "X_test": X_test,
        "y_test": y_test,
    }


if __name__ == "__main__":
    results = train_everything()
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(results, MODEL_FILE)
    BEST_PARAMS_FILE.write_text(json.dumps(results["best_params"], indent=2))
    print(f"\nFigures saved in: {FIGURE_DIR}")
    print(f"Model saved in:   {MODEL_FILE}")
