import numpy as np


class Scaler:
    def fit(self, x):
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0)
        self.sd[self.sd == 0] = 1
        return self

    def transform(self, x):
        return (x - self.mu) / self.sd

    def fit_transform(self, x):
        return self.fit(x).transform(x)


def split(x, y, test=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n = int(len(x) * (1 - test))
    tr, te = idx[:n], idx[n:]
    return x[tr], x[te], y[tr], y[te]
