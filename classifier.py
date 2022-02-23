import numpy as np


def roc_auc_score_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    if pos == 0 or neg == 0:
        return 0.5
    tpr = np.cumsum(y_sorted == 1) / pos
    fpr = np.cumsum(y_sorted == 0) / neg
    tpr = np.concatenate(([0.0], tpr))
    fpr = np.concatenate(([0.0], fpr))
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


class StumpBoostClassifier:
    def __init__(self, n_estimators: int = 25, lr: float = 0.2):
        self.n_estimators = n_estimators
        self.lr = lr
        self.stumps = []
        self.base_score = 0.0

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        p0 = np.clip(y.mean(), 1e-4, 1.0 - 1e-4)
        self.base_score = float(np.log(p0 / (1.0 - p0)))
        F = np.full(y.shape, self.base_score, dtype=float)
        self.stumps = []

        for _ in range(self.n_estimators):
            probs = self._sigmoid(F)
            grad = y - probs
            best = (0, 0.0, 0.0, 0.0, float("inf"))
            for j in range(X.shape[1]):
                vals = np.unique(X[:, j])
                for thr in vals:
                    left = X[:, j] <= thr
                    right = ~left
                    l_val = float(grad[left].mean()) if np.any(left) else 0.0
                    r_val = float(grad[right].mean()) if np.any(right) else 0.0
                    pred = np.where(left, l_val, r_val)
                    loss = float(np.mean((grad - pred) ** 2))
                    if loss < best[4]:
                        best = (j, float(thr), l_val, r_val, loss)
            j, thr, l_val, r_val, _ = best
            step = np.where(X[:, j] <= thr, l_val, r_val)
            F += self.lr * step
            self.stumps.append((j, thr, l_val, r_val))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.base_score, dtype=float)
        for j, thr, l_val, r_val in self.stumps:
            F += self.lr * np.where(X[:, j] <= thr, l_val, r_val)
        return self._sigmoid(F)
