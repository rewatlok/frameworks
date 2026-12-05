import numpy as np


class LDA:
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        n, d = x.shape
        means, priors = [], []
        cov = np.zeros((d, d))
        for c in self.classes_:
            xc = x[y == c]
            mu = xc.mean(axis=0)
            means.append(mu)
            priors.append(len(xc) / n)
            diff = xc - mu
            cov += diff.T @ diff
        cov /= max(n - len(self.classes_), 1)
        cov = cov + 1e-4 * np.eye(d)
        self.means_ = np.vstack(means)
        self.priors_ = np.array(priors)
        self.prec_ = np.linalg.inv(cov)
        return self

    def predict(self, x):
        scores = []
        for mu, pi in zip(self.means_, self.priors_):
            w = self.prec_ @ mu
            scores.append(x @ w - 0.5 * mu @ w + np.log(pi))
        return self.classes_[np.argmax(np.column_stack(scores), axis=1)]
