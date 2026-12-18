import numpy as np

from .linear import softmax
from .tree import Tree


class Forest:
    def __init__(self, classification, n_estimators=100, max_depth=None,
                 min_samples_leaf=1, max_features=None, random_state=42):
        self.classification = classification
        self.n = n_estimators
        self.seed = random_state
        self.params = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                           max_features=max_features)

    def fit(self, x, y):
        rng = np.random.RandomState(self.seed)
        self.trees_ = []
        if self.classification:
            self.classes = np.unique(y)
        for seed in rng.randint(2**31 - 1, size=self.n):
            rows = np.random.RandomState(seed).randint(len(x), size=len(x))
            tree = Tree(self.classification, random_state=seed, **self.params)
            self.trees_.append(tree.fit(x[rows], y[rows]))
        return self

    def predict(self, x):
        if not self.classification:
            return np.mean([tree.predict(x) for tree in self.trees_], axis=0)
        votes = np.zeros((len(x), len(self.classes)))
        for tree in self.trees_:
            # В бутстреп-выборке могут встретиться не все классы.
            columns = np.searchsorted(self.classes, tree.classes)
            votes[:, columns] += tree.leaves[tree.apply(x)]
        return self.classes[votes.argmax(axis=1)]


class Boosting:
    def __init__(self, classification, n_estimators=100, learning_rate=0.1,
                 max_depth=3, min_samples_leaf=1, random_state=42):
        self.classification = classification
        self.n = n_estimators
        self.rate = learning_rate
        self.depth = max_depth
        self.min_leaf = min_samples_leaf
        self.seed = random_state

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        if self.classification:
            self.classes, labels = np.unique(y, return_inverse=True)
            target = np.eye(len(self.classes))[labels]
            self.start = np.log(target.mean(axis=0))
        else:
            target = y[:, None]
            self.start = target.mean(axis=0)
        scores = np.tile(self.start, (len(x), 1))
        self.trees_ = []
        m = target.shape[1]
        for _ in range(self.n):
            # Все деревья одного шага используют одни и те же старые прогнозы.
            residual = target - (softmax(scores) if self.classification else scores)
            stage = []
            for k in range(m):
                tree = Tree(False, self.depth, self.min_leaf, random_state=rng.integers(2**31))
                tree.fit(x, residual[:, k])
                leaf = tree.apply(x)
                if self.classification:
                    # Поправка Ньютона в каждом листе для многоклассовой log-loss.
                    p = target[:, k] - residual[:, k]
                    num = np.bincount(leaf, weights=residual[:, k])
                    den = np.bincount(leaf, weights=p * (1 - p))
                    tree.leaves[:, 0] = (m - 1) / m * np.divide(
                        num, den, out=np.zeros_like(num), where=den > 1e-12)
                scores[:, k] += self.rate * tree.leaves[leaf, 0]
                stage.append(tree)
            self.trees_.append(stage)
        return self

    def predict(self, x):
        scores = np.tile(self.start, (len(x), 1))
        for stage in self.trees_:
            for k, tree in enumerate(stage):
                scores[:, k] += self.rate * tree.predict(x)
        if self.classification:
            return self.classes[scores.argmax(axis=1)]
        return scores[:, 0]
