"""Учебные реализации на NumPy. Обучение и прогнозирование без моделей sklearn."""

from dataclasses import dataclass

import numpy as np


def sigmoid(values):
    return np.exp(-np.logaddexp(0, -values))


def probabilities(positive):
    return np.column_stack((1 - positive, positive))


class OwnKNN:
    def __init__(self, task, n_neighbors=5, weights="uniform", p=2):
        self.task = task
        self.k, self.weights, self.p = n_neighbors, weights, p

    def fit(self, x, y):
        self.x, self.y = x, y
        return self

    def predict(self, x):
        estimates = []
        # Обрабатываем запросы блоками, чтобы ограничить размер массива расстояний.
        for start in range(0, len(x), 64):
            delta = np.abs(x[start:start + 64, None, :] - self.x)
            distance = delta.sum(axis=2) if self.p == 1 else np.sqrt((delta ** 2).sum(axis=2))
            neighbors = np.argsort(distance, axis=1, kind="stable")[:, :self.k]
            targets = self.y[neighbors]
            if self.weights == "uniform":
                estimates.extend(targets.mean(axis=1))
                continue
            nearest = np.take_along_axis(distance, neighbors, axis=1)
            exact = nearest == 0
            inverse = np.divide(1, nearest, out=np.zeros_like(nearest), where=~exact)
            weights = np.where(exact.any(axis=1, keepdims=True), exact, inverse)
            estimates.extend((weights * targets).sum(axis=1) / weights.sum(axis=1))
        return np.asarray(estimates)

    def predict_proba(self, x):
        return probabilities(self.predict(x))


class OwnRegression:
    def __init__(self, task, C=1, alpha=0):
        self.task, self.C, self.alpha = task, C, alpha

    def fit(self, x, y):
        design = np.column_stack((np.ones(len(x)), x))
        if self.task == "regression":
            # Ridge через дополнение системы МНК. Свободный член не штрафуется.
            if self.alpha:
                penalty = np.eye(design.shape[1]) * np.sqrt(self.alpha)
                penalty[0, 0] = 0
                design = np.vstack((design, penalty))
                y = np.r_[y, np.zeros(len(penalty))]
            self.beta = np.linalg.lstsq(design, y, rcond=None)[0]
            return self

        # Суммарная log-loss с L2-штрафом. Шаг Ньютона уменьшается при росте потерь.
        ridge = np.full(design.shape[1], 1 / self.C)
        ridge[0] = 0
        beta = np.zeros(design.shape[1])

        def loss(coef):
            logits = design @ coef
            return (np.logaddexp(0, logits) - y * logits).sum() + (ridge * coef ** 2).sum() / 2

        for _ in range(150):
            prob = sigmoid(design @ beta)
            grad = design.T @ (prob - y) + ridge * beta
            if np.linalg.norm(grad, ord=np.inf) < 1e-6:
                break
            weight = np.maximum(prob * (1 - prob), 1e-12)
            hess = (design.T * weight) @ design + np.diag(ridge)
            step = np.linalg.solve(hess, grad)
            old_loss = loss(beta)
            rate = 1.0
            while rate > 1e-8 and loss(beta - rate * step) > old_loss:
                rate *= .5
            if rate <= 1e-8:
                break
            beta -= rate * step
        self.beta = beta
        return self

    def predict(self, x):
        return self.beta[0] + x @ self.beta[1:]

    def predict_proba(self, x):
        return probabilities(sigmoid(self.predict(x)))


@dataclass
class Node:
    value: float
    feature: int | None = None
    threshold: float | None = None
    left: object = None
    right: object = None


class OwnTree:
    def __init__(self, task, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.task = task
        self.max_depth, self.min_leaf = max_depth, min_samples_leaf
        self.max_features, self.seed = max_features, random_state

    def fit(self, x, y):
        self.rng = np.random.default_rng(self.seed)
        self.root = self._grow(np.asarray(x, dtype=np.float32), np.asarray(y, dtype=float), 0)
        return self

    def _grow(self, x, y, depth):
        node = Node(y.mean())
        n, columns = x.shape
        if n < 2 * self.min_leaf or np.ptp(y) == 0:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        features = (np.arange(columns) if self.max_features is None
                    else self.rng.permutation(columns))
        count = {"sqrt": max(1, int(np.sqrt(columns))), "log2": max(1, int(np.log2(columns)))}
        limit = (max(1, int(self.max_features * columns))
                 if isinstance(self.max_features, float) else count.get(self.max_features, columns))
        candidate = self._split(x, y, features[:limit])
        if candidate is None and limit < columns:
            candidate = self._split(x, y, features[limit:])
        if candidate is None:
            return node
        node.feature, node.threshold = candidate
        inside = x[:, node.feature].astype(float) <= node.threshold
        node.left = self._grow(x[inside], y[inside], depth + 1)
        node.right = self._grow(x[~inside], y[~inside], depth + 1)
        return node

    def _split(self, x, y, features):
        # Для Gini с бинарной меткой и для MSE оптимальный порог имеет тот же вид:
        # максимизируем уменьшение внутригрупповой суммы квадратов (для Gini множитель равен 2).
        values = x[:, features]
        order = np.argsort(values, axis=0, kind="stable")
        sorted_values = np.take_along_axis(values, order, axis=0).astype(float)
        left_count = np.arange(1, len(y))[:, None]
        right_count = len(y) - left_count
        left_sum = np.cumsum(y[order], axis=0)[:-1]
        right_sum = y.sum() - left_sum
        gain = (left_count * right_count / len(y)) * (left_sum / left_count - right_sum / right_count) ** 2
        valid = (np.diff(sorted_values, axis=0) > 1e-7) & (
            (left_count >= self.min_leaf) & (right_count >= self.min_leaf)
        )
        gain[~valid] = -np.inf
        row, col = np.unravel_index(gain.argmax(), gain.shape)
        if gain[row, col] <= 0:
            return None
        threshold = (sorted_values[row, col] + sorted_values[row + 1, col]) / 2
        return features[col], threshold

    def leaf_indices(self, x):
        # Двигаем по дереву индексы объектов, чтобы получать прогнозы целыми листьями.
        x = np.asarray(x, dtype=np.float32)
        stack = [(self.root, np.arange(len(x)))]
        while stack:
            node, rows = stack.pop()
            if not len(rows):
                continue
            if node.feature is None:
                yield node, rows
            else:
                inside = x[rows, node.feature].astype(float) <= node.threshold
                stack.extend(((node.left, rows[inside]), (node.right, rows[~inside])))

    def predict(self, x):
        out = np.empty(len(x))
        for node, rows in self.leaf_indices(x):
            out[rows] = node.value
        return out

    def predict_proba(self, x):
        return probabilities(self.predict(x))


class OwnForest:
    def __init__(self, task, n_estimators=100, max_depth=None,
                 min_samples_leaf=1, max_features=None, random_state=42):
        self.task, self.n_estimators, self.seed = task, n_estimators, random_state
        self.params = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
                       "max_features": max_features}
        if task == "classification" and max_features is None:
            self.params["max_features"] = "sqrt"

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_estimators):
            # Bootstrap по строкам и независимый выбор признаков в узлах каждого дерева.
            rows = rng.integers(len(y), size=len(y))
            tree = OwnTree(self.task, **self.params, random_state=int(rng.integers(2**31)))
            self.trees.append(tree.fit(x[rows], y[rows]))
        return self

    def predict(self, x):
        return np.mean([tree.predict(x) for tree in self.trees], axis=0)

    def predict_proba(self, x):
        return probabilities(self.predict(x))


class OwnBoosting:
    def __init__(self, task, n_estimators=100, max_depth=3, learning_rate=.1,
                 min_samples_leaf=1, random_state=42):
        self.task, self.n_estimators, self.rate = task, n_estimators, learning_rate
        self.tree_params = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
                            "random_state": random_state}

    def fit(self, x, y):
        classification = self.task == "classification"
        mean = float(y.mean())
        if classification:
            mean = np.clip(mean, 1e-8, 1 - 1e-8)
            self.initial = np.log(mean / (1 - mean))
        else:
            self.initial = mean
        scores = np.full(len(y), self.initial, dtype=float)
        self.trees = []
        for _ in range(self.n_estimators):
            prediction = sigmoid(scores) if classification else scores
            residuals = y - prediction
            tree = OwnTree("regression", **self.tree_params).fit(x, residuals)
            if classification:
                # Для log-loss пересчитываем значения листьев одним шагом Ньютона.
                for node, rows in tree.leaf_indices(x):
                    hessian = (prediction[rows] * (1 - prediction[rows])).sum()
                    node.value = residuals[rows].sum() / max(hessian, 1e-12)
            scores += self.rate * tree.predict(x)
            self.trees.append(tree)
        return self

    def predict(self, x):
        scores = np.full(len(x), self.initial, dtype=float)
        for tree in self.trees:
            scores += self.rate * tree.predict(x)
        return scores

    def predict_proba(self, x):
        return probabilities(sigmoid(self.predict(x)))
