"""Проверка итоговых таблиц без повторного обучения моделей."""

import numpy as np
import pandas as pd

from .experiment import CLASS, ROOT, load


def classification_metrics(y, pred):
    labels = np.unique(y)
    if not np.isin(pred, labels).all():
        raise ValueError("Недопустимое значение класса")
    actual = y[:, None] == labels
    predicted = pred[:, None] == labels
    hits = (actual & predicted).sum(axis=0)
    f1 = 2 * hits / (actual.sum(axis=0) + predicted.sum(axis=0))
    return {"Macro-F1": f1.mean(), "Accuracy": (pred == y).mean(),
            "Balanced accuracy": (hits / actual.sum(axis=0)).mean()}


def regression_metrics(y, pred):
    error = y - pred
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error ** 2)),
            "R²": 1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)}


def check_predictions(task, results):
    """Сверить индексы, ответы и все три метрики каждой модели с исходными данными."""
    _, _, y, train, test = load(task)
    truth = y[test]
    if task == CLASS:
        suffix, metrics = "classification", classification_metrics
        constant = pd.Series(y[train]).mode().iloc[0]
    else:
        suffix, metrics = "regression", regression_metrics
        constant = np.median(y[train])
    controls = metrics(truth, np.full(len(test), constant))
    rows = []
    for lab, group in results.groupby("ЛР"):
        path = ROOT / "results" / "predictions" / f"lab{lab}_{suffix}.csv"
        saved = pd.read_csv(path, float_precision="round_trip")
        np.testing.assert_array_equal(saved["Индекс"], test)
        np.testing.assert_array_equal(saved["Факт"], truth)
        for _, row in group.iterrows():
            key = f"{row['Реализация']}: {row['Этап']}"
            pred = saved[key].to_numpy()
            scores = metrics(truth, pred)
            for name, value in scores.items():
                np.testing.assert_allclose(value, row[name], rtol=0, atol=1e-12,
                                           err_msg=f"{path.name}: {key}, {name}")
            if row["Этап"] != "Настройка":
                continue
            detail = {"Алгоритм": row["Алгоритм"], "Реализация": row["Реализация"]}
            if task == CLASS:
                detail["Найдено B"] = np.sum((pred == "B") & (truth == "B"))
                detail["Ложных B"] = np.sum((pred == "B") & (truth != "B"))
            else:
                detail["Снижение MAE, %"] = 100 * (1 - scores["MAE"] / controls["MAE"])
                detail["90% ошибок до, п. п."] = 100 * np.quantile(np.abs(truth - pred), 0.9)
            rows.append(detail)
    return constant, controls, pd.DataFrame(rows)
