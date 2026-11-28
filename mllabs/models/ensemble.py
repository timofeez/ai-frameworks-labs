"""Случайный лес и градиентный бустинг поверх собственного дерева (tree.build_tree)."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .tree import Binner, build_tree, class_weights


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


# ------------------------------------------------------------------ Random forest

def _fit_forest_tree(Xb, y, w, n_bins, params, seed, bootstrap):
    rng = np.random.default_rng(seed)
    if bootstrap:
        # Бутстрэп через веса: объект, выбранный k раз, получает вес k.
        counts = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        w = w * counts
    return build_tree(Xb, y, w, n_bins, rng=rng, **params)


class _ForestBase(BaseEstimator):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True, max_bins=64,
                 n_jobs=-1, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_bins = max_bins
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _fit(self, X, y, w):
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        params = dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                      min_samples_leaf=self.min_samples_leaf, max_features=self.max_features)
        seeds = np.random.default_rng(self.random_state).integers(0, 2**31, self.n_estimators)
        # Деревья независимы, поэтому обучаются параллельно.
        self.trees_ = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_forest_tree)(Xb, y, w, self.binner_.n_bins_, params, s, self.bootstrap)
            for s in seeds)
        gains = np.sum([t.gain_by_feature / max(t.gain_by_feature.sum(), 1e-12)
                        for t in self.trees_], axis=0)
        self.feature_importances_ = gains / gains.sum()
        return self

    def _raw_predict(self, X):
        Xb = self.binner_.transform(X)
        return np.mean([t.predict(Xb) for t in self.trees_], axis=0)


class RandomForestRegressorScratch(RegressorMixin, _ForestBase):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=1.0, bootstrap=True, max_bins=64,
                 n_jobs=-1, random_state=None):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                         max_features, bootstrap, max_bins, n_jobs, random_state)

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        return self._fit(X, y, np.ones(len(y)))

    def predict(self, X):
        return self._raw_predict(X)


class RandomForestClassifierScratch(ClassifierMixin, _ForestBase):
    """Вероятность — среднее долей класса 1 в листьях деревьев (как в sklearn)."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True, max_bins=64,
                 class_weight=None, n_jobs=-1, random_state=None):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                         max_features, bootstrap, max_bins, n_jobs, random_state)
        self.class_weight = class_weight

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        y = (np.asarray(y) == self.classes_[1]).astype(float)
        return self._fit(X, y, class_weights(y, self.class_weight))

    def predict_proba(self, X):
        p = self._raw_predict(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


# -------------------------------------------------------------- Gradient boosting

class _BoostingBase(BaseEstimator):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1,
                 subsample=1.0, max_features=None, max_bins=64, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.max_bins = max_bins
        self.random_state = random_state

    def _sample_weights(self, rng, base_w):
        if self.subsample >= 1.0:
            return base_w
        # Стохастический бустинг: каждое дерево видит случайную долю объектов.
        mask = rng.random(len(base_w)) < self.subsample
        return base_w * mask

    def _grow(self, Xb, target, w, rng):
        return build_tree(Xb, target, w, self.binner_.n_bins_, max_depth=self.max_depth,
                          min_samples_leaf=self.min_samples_leaf,
                          max_features=self.max_features, rng=rng)

    def _raw_predict(self, X):
        Xb = self.binner_.transform(X)
        out = np.full(len(Xb), self.init_)
        for tree in self.trees_:
            out += self.learning_rate * tree.predict(Xb)
        return out

    def _finish(self):
        gains = np.sum([t.gain_by_feature for t in self.trees_], axis=0)
        self.feature_importances_ = gains / max(gains.sum(), 1e-12)
        return self


class GradientBoostingRegressorScratch(RegressorMixin, _BoostingBase):
    """Квадратичная потеря: каждое новое дерево приближает остатки y - F(x)."""

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        self.init_ = y.mean()
        F = np.full(len(y), self.init_)
        self.trees_, self.train_loss_ = [], []
        for _ in range(self.n_estimators):
            residual = y - F                     # антиградиент квадратичной потери
            tree = self._grow(Xb, residual, self._sample_weights(rng, np.ones(len(y))), rng)
            F += self.learning_rate * tree.predict(Xb)
            self.trees_.append(tree)
            self.train_loss_.append(float(np.mean((y - F) ** 2)))
        return self._finish()

    def predict(self, X):
        return self._raw_predict(X)


class GradientBoostingClassifierScratch(ClassifierMixin, _BoostingBase):
    """Логистическая потеря. Дерево строится по остаткам y - p,
    а значения листьев пересчитываются шагом Ньютона: sum(y - p) / sum(p(1 - p))."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1,
                 subsample=1.0, max_features=None, max_bins=64, class_weight=None,
                 random_state=None):
        super().__init__(n_estimators, learning_rate, max_depth, min_samples_leaf,
                         subsample, max_features, max_bins, random_state)
        self.class_weight = class_weight

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        y = (np.asarray(y) == self.classes_[1]).astype(float)
        rng = np.random.default_rng(self.random_state)
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        base_w = class_weights(y, self.class_weight)
        p0 = np.average(y, weights=base_w)
        self.init_ = np.log(p0 / (1 - p0))       # начальное приближение — логарифм шансов
        F = np.full(len(y), self.init_)
        self.trees_, self.train_loss_ = [], []
        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            residual = y - p
            w = self._sample_weights(rng, base_w)
            tree = self._grow(Xb, residual, w, rng)
            leaves = tree.apply(Xb)
            num = np.bincount(leaves, weights=w * residual, minlength=len(tree.value))
            den = np.bincount(leaves, weights=w * p * (1 - p), minlength=len(tree.value))
            has = den > 1e-12
            tree.value[has] = num[has] / den[has]
            F += self.learning_rate * tree.value[leaves]
            self.trees_.append(tree)
            pf = np.clip(_sigmoid(F), 1e-12, 1 - 1e-12)
            self.train_loss_.append(float(-np.mean(y * np.log(pf) + (1 - y) * np.log(1 - pf))))
        return self._finish()

    def predict_proba(self, X):
        p = _sigmoid(self._raw_predict(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
