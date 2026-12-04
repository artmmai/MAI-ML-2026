import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)

    order = np.argsort(feature_vector)
    feature_sorted = feature_vector[order]
    target_sorted = target_vector[order]

    # Порог можно поставить только между разными соседними значениями
    diff_mask = feature_sorted[1:] != feature_sorted[:-1]
    thresholds = (feature_sorted[1:] + feature_sorted[:-1]) / 2

    # Число объектов слева и справа для каждого возможного разбиения
    left_size = np.arange(1, len(feature_vector))
    right_size = len(feature_vector) - left_size

    left_ones = np.cumsum(target_sorted)[:-1]
    right_ones = target_sorted.sum() - left_ones

    p1_left = left_ones / left_size
    p1_right = right_ones / right_size

    h_left = 1 - p1_left ** 2 - (1 - p1_left) ** 2
    h_right = 1 - p1_right ** 2 - (1 - p1_right) ** 2

    ginis = -(left_size / len(feature_vector)) * h_left - (right_size / len(feature_vector)) * h_right

    # Учитываем минимальное количество объектов в каждом листе
    good = diff_mask & (left_size >= min_samples_leaf) & (right_size >= min_samples_leaf)
    thresholds = thresholds[good]
    ginis = ginis[good]

    if len(thresholds) == 0:
        return thresholds, ginis, None, None

    # При равных значениях выбирается первый, то есть минимальный порог
    best_idx = np.argmax(ginis)
    threshold_best = thresholds[best_idx]
    gini_best = ginis[best_idx]

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    # Эти методы нужны, чтобы sklearn мог копировать дерево для кросс-валидации
    def get_params(self, deep=True):
        return {
            "feature_types": self._feature_types,
            "max_depth": self._max_depth,
            "min_samples_split": self._min_samples_split,
            "min_samples_leaf": self._min_samples_leaf,
        }

    def set_params(self, **params):
        for name, value in params.items():
            setattr(self, "_" + name, value)
        return self

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self._max_depth is not None and depth >= self._max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if self._min_samples_split is not None and len(sub_y) < self._min_samples_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        min_leaf = 1
        if self._min_samples_leaf is not None:
            min_leaf = self._min_samples_leaf

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}

                for key, current_count in counts.items():
                    current_click = clicks[key] if key in clicks else 0
                    ratio[key] = current_click / current_count

                # Упорядочиваем категории по доле объектов класса 1
                sorted_categories = list(map(
                    lambda x: x[0],
                    sorted(ratio.items(), key=lambda x: x[1])
                ))
                categories_map = dict(zip(sorted_categories, range(len(sorted_categories))))
                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])
            else:
                raise ValueError

            if len(np.unique(feature_vector)) == 1:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, min_leaf)

            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best

        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(
            sub_X[np.logical_not(split)],
            sub_y[np.logical_not(split)],
            node["right_child"],
            depth + 1
        )

    def _predict_node(self, x, node):
        # Если дошли до листа, возвращаем записанный в нём класс
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]

        if self._feature_types[feature] == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])

        if x[feature] in node["categories_split"]:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self._tree = {}
        self.classes_ = np.unique(y)
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = []

        for x in X:
            predicted.append(self._predict_node(x, self._tree))

        return np.array(predicted)

    def get_depth(self):
        def count_depth(node):
            if node["type"] == "terminal":
                return 0
            left_depth = count_depth(node["left_child"])
            right_depth = count_depth(node["right_child"])
            return 1 + max(left_depth, right_depth)

        if not self._tree:
            return 0
        return count_depth(self._tree)
