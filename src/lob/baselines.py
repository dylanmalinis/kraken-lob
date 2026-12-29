"""The models: three simple rules, logistic regression and LightGBM.

A model takes training features, training classes and test features. It returns the
predicted classes and, if it has them, the probabilities of down, flat and up.
"""

from collections.abc import Callable

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lob.features import FEATURES
from lob.labels import CLASSES, DOWN, FLAT, UP

SEED = 0

LIGHTGBM_SETTINGS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 200,
    "random_state": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 4,
    "verbose": -1,
}
LOGISTIC_SETTINGS = {"alpha": 1.0, "max_iter": 2000}

Prediction = tuple[np.ndarray, np.ndarray | None]
Model = Callable[[np.ndarray, np.ndarray, np.ndarray], Prediction]


def class_frequencies(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> Prediction:
    """Guesses at random with the class frequencies of the training data.

    Always naming the most common class would score only about 0.17 in macro F1, which even
    a random guess beats, so it would be too easy a floor.
    """
    shares = np.bincount(y_train, minlength=len(CLASSES)) / len(y_train)
    guesses = np.random.default_rng(SEED).choice(CLASSES, size=len(x_test), p=shares)
    return guesses, np.tile(shares, (len(x_test), 1))


def sign_rule(feature: str) -> Model:
    """Predicts that the price moves in the direction of one feature's sign.

    Small values mean flat. The cut-off gives as many flat predictions on the training data
    as it has flat rows.
    """
    column = FEATURES.index(feature)

    def predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> Prediction:
        cutoff = np.quantile(np.abs(x_train[:, column]), np.mean(y_train == FLAT))
        values = x_test[:, column]
        return np.where(values > cutoff, UP, np.where(values < -cutoff, DOWN, FLAT)), None

    return predict


def _fit_predict(model, x_train, y_train, x_test) -> Prediction:
    model.fit(x_train, y_train)
    # A class that never occurs in training has no column.
    probabilities = np.zeros((len(x_test), len(CLASSES)))
    probabilities[:, model.classes_] = model.predict_proba(x_test)
    return probabilities.argmax(axis=1), probabilities


def logistic_regression(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> Prediction:
    model = make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC_SETTINGS))
    return _fit_predict(model, x_train, y_train, x_test)


def lightgbm(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> Prediction:
    return _fit_predict(LGBMClassifier(**LIGHTGBM_SETTINGS), x_train, y_train, x_test)


SIMPLE_MODELS: dict[str, Model] = {
    "class frequencies": class_frequencies,
    "imbalance sign": sign_rule("imbalance_1"),
    "momentum": sign_rule("return_10"),
}
MODELS: dict[str, Model] = {
    **SIMPLE_MODELS,
    "logistic regression": logistic_regression,
    "LightGBM": lightgbm,
}
