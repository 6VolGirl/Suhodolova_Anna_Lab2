"""Сокращение признаков: константы, сильные корреляции и мультиколлинеарность (VIF)."""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin


def to_dense(X):
    return X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)


def vif_values(X, ridge=1e-6):
    """VIF каждого столбца = диагональ обратной корреляционной матрицы.
    Малая добавка ridge нужна, чтобы точные зависимости (например, сумма dummy-столбцов) давали огромный VIF, а не ошибку."""
    corr = np.nan_to_num(np.corrcoef(X, rowvar=False))
    return np.diag(np.linalg.inv(corr + ridge * np.eye(corr.shape[0])))


class FeatureReducer(BaseEstimator, TransformerMixin):
    """Оставляет подмножество столбцов; всё считается только на обучающей части (внутри Pipeline и кросс-валидации).
    1) убирает константные столбцы;
    2) из каждой пары с |r| > corr_threshold оставляет столбец, сильнее связанный с log1p(цены);
    3) пока максимальный VIF > vif_threshold, убирает из столбцов с VIF выше порога наименее связанный с ценой.
    None отключает шаг."""

    def __init__(self, corr_threshold=0.95, vif_threshold=10.0):
        self.corr_threshold = corr_threshold
        self.vif_threshold = vif_threshold

    def fit(self, X, y=None):
        X = to_dense(X)
        self.n_features_in_ = X.shape[1]
        keep = np.where(X.std(axis=0) > 1e-12)[0]
        X = X[:, keep]
        corr = np.nan_to_num(np.corrcoef(X, rowvar=False))
        if y is None:
            relevance = np.zeros(len(keep))
        else:
            target = np.log1p(np.asarray(y, dtype=float))
            relevance = np.abs(np.nan_to_num([np.corrcoef(X[:, j], target)[0, 1] for j in range(X.shape[1])]))
        idx = np.argsort(-relevance, kind="stable")          # самые полезные для цены — первыми
        if self.corr_threshold is not None:
            kept = []
            for j in idx:
                if all(abs(corr[j, i]) <= self.corr_threshold for i in kept):
                    kept.append(j)
            idx = np.array(sorted(kept))
        else:
            idx = np.sort(idx)
        if self.vif_threshold is not None:
            while len(idx) > 1:
                sub = corr[np.ix_(idx, idx)]
                vif = np.diag(np.linalg.inv(sub + 1e-6 * np.eye(len(idx))))
                bad = np.where(vif > self.vif_threshold)[0]
                if len(bad) == 0:
                    break
                idx = np.delete(idx, bad[np.argmin(relevance[idx[bad]])])
        self.keep_ = keep[idx]
        return self

    def transform(self, X):
        return to_dense(X)[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)[self.keep_]