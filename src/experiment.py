from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model, neighbors, tree
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, r2_score, root_mean_squared_error)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .ensembles import Boosting, Forest
from .linear import Linear, Logistic
from .neighbors import KNN
from .tree import Tree

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
NAMES = {1: "kNN", 2: "Линейные модели", 3: "Дерево", 4: "Случайный лес", 5: "Бустинг"}
CLASS = "Классификация"
REG = "Регрессия"


def load(task):
    if task == CLASS:
        df = pd.read_csv(ROOT / "data/balance-scale.data",
                         names=["class", "weight_L", "arm_L", "weight_R", "arm_R"])
        x, y = df.iloc[:, 1:], df["class"]
        train, test = train_test_split(df.index.to_numpy(), test_size=0.2,
                                       stratify=y, random_state=SEED)
    else:
        df = pd.read_csv(ROOT / "data/istanbul.csv")
        x, y = df.iloc[:, 1:], df["ISE_TL"]
        train, test = np.split(df.index.to_numpy(), [int(0.8 * len(df))])
    return df, x.to_numpy(dtype=float), y.to_numpy(), train, test


def estimator(lab, task, own, params):
    cls = task == CLASS
    if lab == 2:
        if cls:
            return Logistic(**params) if own else linear_model.LogisticRegression(
                max_iter=2000, tol=1e-9, **params)
        if own:
            return Linear(**params)
        return linear_model.Ridge(**params) if params["alpha"] else linear_model.LinearRegression()
    if own:
        model = {1: KNN, 3: Tree, 4: Forest, 5: Boosting}[lab]
        return model(cls, **params)
    models = {
        1: (neighbors.KNeighborsClassifier, neighbors.KNeighborsRegressor),
        3: (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor),
        4: (ensemble.RandomForestClassifier, ensemble.RandomForestRegressor),
        5: (ensemble.GradientBoostingClassifier, ensemble.GradientBoostingRegressor),
    }
    return models[lab][0 if cls else 1](**params)


def pipeline(lab, task, own, interactions, params):
    steps = []
    if interactions:
        steps.append(PolynomialFeatures(2, interaction_only=True, include_bias=False))
    if lab in (1, 2):
        steps.append(StandardScaler())
    steps.append(estimator(lab, task, own, params))
    return make_pipeline(*steps)


def validation_folds(task, x, y):
    cv = (StratifiedKFold(4, shuffle=True, random_state=SEED)
          if task == CLASS else TimeSeriesSplit(4))
    return list(cv.split(x, y))


def search(lab, task, x, y, variants):
    """На вход подаётся только обучающая часть. В случае равенства оставляем первый вариант."""
    folds = validation_folds(task, x, y)
    cls = task == CLASS

    def measure(variant, own):
        name, interactions, params = variant
        scores = []
        for train, val in folds:
            model = pipeline(lab, task, own, interactions, params)
            pred = model.fit(x[train], y[train]).predict(x[val])
            scores.append(f1_score(y[val], pred, average="macro") if cls
                          else mean_absolute_error(y[val], pred))
        return {"Реализация": "Своя" if own else "sklearn", "Вариант": name,
                **dict(zip(["I", "II", "III", "IV"], scores)),
                "Среднее": np.mean(scores), "σ": np.std(scores)}

    rows = [measure(variant, False) for variant in variants]
    means = [row["Среднее"] for row in rows]
    best = np.argmax(means) if cls else np.argmin(means)
    # Свои модели проверяем после фиксации параметров, без второго подбора.
    for idx in dict.fromkeys([0, best]):
        rows.append(measure(variants[idx], True))
    return pd.DataFrame(rows), variants[best]


def evaluate(lab, task, data, base, selected):
    _, x, y, train, test = data
    rows, predictions = [], {}
    for stage, (name, interactions, params) in [("База", base), ("Настройка", selected)]:
        for own, source in [(False, "sklearn"), (True, "Своя")]:
            model = pipeline(lab, task, own, interactions, params)
            pred = model.fit(x[train], y[train]).predict(x[test])
            predictions[source, stage] = pred
            true = y[test]
            if task == CLASS:
                metrics = {"Macro-F1": f1_score(true, pred, average="macro"),
                           "Accuracy": accuracy_score(true, pred),
                           "Balanced accuracy": balanced_accuracy_score(true, pred)}
            else:
                metrics = {"MAE": mean_absolute_error(true, pred),
                           "RMSE": root_mean_squared_error(true, pred), "R²": r2_score(true, pred)}
            rows.append({"ЛР": lab, "Алгоритм": NAMES[lab], "Реализация": source,
                         "Этап": stage, "Вариант": name, **metrics})
    result = pd.DataFrame(rows)
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    suffix = "classification" if task == CLASS else "regression"
    filename = f"lab{lab}_{suffix}.csv"
    result.to_csv(folder / filename, index=False)
    details = pd.DataFrame({"Индекс": test, "Факт": y[test]})
    for (source, stage), pred in predictions.items():
        details[f"{source}: {stage}"] = pred
    (folder / "predictions").mkdir(exist_ok=True)
    details.to_csv(folder / "predictions" / filename, index=False)
    return result, predictions
