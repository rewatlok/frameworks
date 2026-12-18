import numpy as np


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class Linear:
    def __init__(self, alpha=0):
        self.alpha = alpha

    def fit(self, x, y):
        # Центрирование позволяет не штрафовать свободный член.
        a, b = x - x.mean(axis=0), y - y.mean()
        if self.alpha:
            a = np.vstack([a, np.sqrt(self.alpha) * np.eye(x.shape[1])])
            b = np.r_[b, np.zeros(x.shape[1])]
        self.coef_ = np.linalg.lstsq(a, b, rcond=None)[0]
        self.bias = y.mean() - x.mean(axis=0) @ self.coef_
        return self

    def predict(self, x):
        return x @ self.coef_ + self.bias


class Logistic:
    def __init__(self, C=1):
        self.C = C

    def fit(self, x, y):
        self.classes, labels = np.unique(y, return_inverse=True)
        target = np.eye(len(self.classes))[labels]
        a = np.column_stack([x, np.ones(len(x))])
        w = np.zeros((a.shape[1], target.shape[1]))
        # Градиентный спуск с ускорением и шагом по верхней оценке кривизны.
        step = 1 / (0.5 * np.linalg.norm(a, 2) ** 2 + 1 / self.C)
        v = w
        for i in range(5000):
            grad = a.T @ (softmax(a @ v) - target)
            grad[:-1] += v[:-1] / self.C
            if np.max(np.abs(grad)) < 1e-7:
                break
            new = v - step * grad
            v = new + i / (i + 3) * (new - w)
            w = new
        self.coef_ = w
        return self

    def predict(self, x):
        scores = x @ self.coef_[:-1] + self.coef_[-1]
        return self.classes[scores.argmax(axis=1)]
