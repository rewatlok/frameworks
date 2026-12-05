import numpy as np


class Huber:
    def __init__(self, delta=1.35, iters=40):
        self.delta = delta
        self.iters = iters

    def fit(self, x, y):
        xb = np.column_stack([np.ones(len(x)), x])
        w = np.linalg.lstsq(xb, y, rcond=None)[0]
        for _ in range(self.iters):
            r = y - xb @ w
            wt = np.ones(len(y))
            big = np.abs(r) > self.delta
            wt[big] = self.delta / np.abs(r[big])
            sw = np.sqrt(wt)
            w = np.linalg.lstsq(xb * sw[:, None], y * sw, rcond=None)[0]
        self.w_ = w
        return self

    def predict(self, x):
        xb = np.column_stack([np.ones(len(x)), x])
        return xb @ self.w_
