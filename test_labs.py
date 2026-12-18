import unittest

import numpy as np
import pandas as pd

from src.checks import check_predictions
from src.experiment import CLASS, REG, ROOT, load, pipeline, search, validation_folds
from src.neighbors import KNN


class ExperimentTests(unittest.TestCase):
    def test_no_data_leakage(self):
        for task in (CLASS, REG):
            _, x, y, train, test = load(task)
            np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(y)))
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(len(np.unique(x, axis=0)), len(x))
            folds = validation_folds(task, x[train], y[train])
            self.assertEqual(len(folds), 4)
            for fit, val in folds:
                self.assertEqual(np.intersect1d(fit, val).size, 0)
                if task == REG:
                    self.assertLess(train[fit].max(), train[val].min())
                    self.assertLess(train[val].max(), test.min())
                else:
                    self.assertEqual(set(y[train[val]]), {"B", "L", "R"})
                model = pipeline(1, task, False, False, {})
                model.fit(x[train[fit]], y[train[fit]])
                np.testing.assert_allclose(model[0].mean_, x[train[fit]].mean(axis=0))

    def test_baseline_wins_tie(self):
        x = np.arange(20.0)[:, None]
        variants = [("База", False, {"n_neighbors": 1}), ("Другая", False, {"n_neighbors": 2})]
        _, selected = search(1, REG, x, np.ones(len(x)), variants)
        self.assertEqual(selected, variants[0])

    def test_exact_neighbours(self):
        model = KNN(False, n_neighbors=3, weights="distance")
        model.fit(np.array([[0.], [0.], [2.]]), np.array([1., 3., 100.]))
        np.testing.assert_allclose(model.predict(np.array([[0.]])), [2.])

    def test_reference_models(self):
        rng = np.random.default_rng(934)
        x = rng.normal(size=(90, 3))
        y = 1.4 * x[:, 0] + 0.2 * x[:, 1] - x[:, 2]
        labels = np.array(["B", "L", "R"])[np.digitize(y, [-0.5, 0.5])]
        test = rng.normal(size=(32, 3))
        for lab, task, params in [
            (1, CLASS, {"weights": "distance", "p": 1}),
            (1, REG, {"weights": "distance"}),
            (2, CLASS, {"C": 1}),
            (2, REG, {"alpha": 10}),
            (3, REG, {"max_depth": 2, "random_state": 42}),
            (5, REG, {"max_depth": 1, "n_estimators": 12, "random_state": 42}),
        ]:
            with self.subTest(lab=lab, task=task):
                target = labels if task == CLASS else y
                own, reference = [pipeline(lab, task, flag, False, params)
                                  .fit(x, target).predict(test) for flag in (True, False)]
                if task == CLASS:
                    np.testing.assert_array_equal(own, reference)
                else:
                    np.testing.assert_allclose(own, reference, atol=1e-9)

    def test_tree_and_ensemble_invariants(self):
        x = np.repeat(np.arange(3.0), 15)[:, None]
        for lab in [3, 4, 5]:
            params = {"max_depth": 2, "random_state": 42}
            if lab != 3:
                params["n_estimators"] = 7
            for task in [CLASS, REG]:
                with self.subTest(lab=lab, task=task):
                    target = np.repeat(["B", "L", "R"], 15) if task == CLASS else np.ones(len(x))
                    model = pipeline(lab, task, True, False, params).fit(x, target)
                    np.testing.assert_array_equal(model.predict(x), target)
                    if lab != 3:
                        self.assertEqual(len(model[-1].trees_), params["n_estimators"])

    def test_saved_predictions(self):
        for task, suffix in [(CLASS, "classification"), (REG, "regression")]:
            results = pd.concat([pd.read_csv(ROOT / "results" / f"lab{i}_{suffix}.csv")
                                 for i in range(1, 6)])
            self.assertEqual(len(results), 20)
            self.assertFalse(results.duplicated(["ЛР", "Реализация", "Этап"]).any())
            check_predictions(task, results)


if __name__ == "__main__":
    unittest.main()
