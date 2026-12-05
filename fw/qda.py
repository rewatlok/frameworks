import numpy as np


class QDA:
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        n, d = x.shape
        self.means_, self.priors_, self.prec_, self.logdet_ = [], [], [], []
        for c in self.classes_:
            xc = x[y == c]
            mu = xc.mean(axis=0)
            diff = xc - mu
            cov = (diff.T @ diff) / max(len(xc) - 1, 1)
            cov = cov + 1e-2 * np.eye(d)
            _, logdet = np.linalg.slogdet(cov)
            self.means_.append(mu)
            self.priors_.append(len(xc) / n)
            self.prec_.append(np.linalg.inv(cov))
            self.logdet_.append(logdet)
        return self

    def _score(self, x, k):
        diff = x - self.means_[k]
        quad = np.sum(diff @ self.prec_[k] * diff, axis=1)
        return -0.5 * self.logdet_[k] - 0.5 * quad + np.log(self.priors_[k])

    def predict(self, x):
        scores = np.column_stack([self._score(x, k) for k in range(len(self.classes_))])
        return self.classes_[np.argmax(scores, axis=1)]
