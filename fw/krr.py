import numpy as np


def _rbf(a, b, gamma):
    d = np.sum((a[:, None] - b[None, :]) ** 2, axis=2)
    return np.exp(-gamma * d)


class KernelRidge:
    def __init__(self, gamma=None, lam=0.1):
        self.gamma = gamma
        self.lam = lam

    def fit(self, x, y):
        self.x_ = x
        if self.gamma is None:
            rng = np.random.default_rng(0)
            n = len(x)
            i = rng.integers(0, n, size=min(n, 250))
            j = rng.integers(0, n, size=min(n, 250))
            dist = np.median(np.sum((x[i] - x[j]) ** 2, axis=1))
            self.gamma_ = 1.0 / dist if dist > 0 else 1.0
        else:
            self.gamma_ = self.gamma
        k = _rbf(x, x, self.gamma_)
        self.alpha_ = np.linalg.solve(k + self.lam * np.eye(len(x)), y)
        return self

    def predict(self, x):
        return _rbf(x, self.x_, self.gamma_) @ self.alpha_
