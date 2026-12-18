import numpy as np


class Tree:
    def __init__(self, classification, max_depth=None, min_samples_leaf=1,
                 max_features=None, random_state=42):
        self.classification = classification
        self.max_depth = max_depth
        self.min_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = random_state

    def fit(self, x, y):
        self.rng = np.random.default_rng(self.seed)
        self.leaves = []
        if self.classification:
            self.classes, labels = np.unique(y, return_inverse=True)
            target = np.eye(len(self.classes))[labels]
        else:
            target = y[:, None]
        self.root_ = self._build(x, target, 0)
        self.leaves = np.array(self.leaves)
        return self

    def _build(self, x, target, depth):
        n, d = x.shape
        stop = (n < 2 * self.min_leaf or np.all(target == target[0])
                or depth == self.max_depth)
        best = None
        if not stop:
            # Для one-hot это уменьшение нечистоты Джини, для чисел — суммы
            # квадратов ошибок. Суммы слева получаем одним проходом по столбцу.
            total = target.sum(axis=0)
            score = total @ total / n
            sizes = np.arange(1, n)
            count = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else d
            for j, col in enumerate(self.rng.permutation(d)):
                if j >= count and best is not None:
                    break
                order = np.argsort(x[:, col])
                values = x[order, col]
                valid = ((values[1:] > values[:-1]) & (sizes >= self.min_leaf)
                         & (n - sizes >= self.min_leaf))
                if not valid.any():
                    continue
                left = np.cumsum(target[order], axis=0)[:-1]
                right = total - left
                scores = (left ** 2).sum(axis=1) / sizes + (right ** 2).sum(axis=1) / (n - sizes)
                scores[~valid] = -np.inf
                k = scores.argmax()
                if scores[k] > score:
                    score = scores[k]
                    best = col, (values[k] + values[k + 1]) / 2
        if best is None:
            self.leaves.append(target.mean(axis=0))
            return len(self.leaves) - 1
        col, threshold = best
        left = x[:, col] <= threshold
        return (col, threshold, self._build(x[left], target[left], depth + 1),
                self._build(x[~left], target[~left], depth + 1))

    def apply(self, x):
        ids = np.empty(len(x), dtype=int)

        def visit(node, rows):
            if isinstance(node, int):
                ids[rows] = node
                return
            col, threshold, left, right = node
            mask = x[rows, col] <= threshold
            visit(left, rows[mask])
            visit(right, rows[~mask])

        visit(self.root_, np.arange(len(x)))
        return ids

    def predict(self, x):
        values = self.leaves[self.apply(x)]
        if self.classification:
            return self.classes[values.argmax(axis=1)]
        return values[:, 0]
