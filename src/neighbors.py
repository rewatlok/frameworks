import numpy as np


class KNN:
    def __init__(self, classification, n_neighbors=5, weights="uniform", p=2):
        self.classification = classification
        self.k, self.weights, self.p = n_neighbors, weights, p

    def fit(self, x, y):
        self.x_ = x
        if self.classification:
            self.classes, labels = np.unique(y, return_inverse=True)
            self.values = np.eye(len(self.classes))[labels]
        else:
            self.values = y[:, None]
        return self

    def predict(self, x):
        delta = np.abs(x[:, None] - self.x_)
        dist = np.sum(delta ** self.p, axis=2) ** (1 / self.p)
        idx = np.argsort(dist, axis=1, kind="stable")[:, :self.k]
        d = np.take_along_axis(dist, idx, axis=1)
        w = np.ones_like(d)
        if self.weights == "distance":
            # При точном совпадении учитываем только совпавшие объекты.
            zero = d == 0
            np.divide(1, d, where=~zero, out=w)
            w = np.where(zero.any(axis=1, keepdims=True), zero, w)
        result = (self.values[idx] * w[:, :, None]).sum(axis=1) / w.sum(axis=1)[:, None]
        if self.classification:
            return self.classes[result.argmax(axis=1)]
        return result[:, 0]
