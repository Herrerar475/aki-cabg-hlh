"""Pipelines y espacios de búsqueda de los tres candidatos (SAP §7-§8).

Nombres:
- RL: regresión logística regularizada (elastic net; solver saga).
- RF: Random Forest (Breiman, 2001).
- XGB: XGBoost (Chen & Guestrin, 2016).
- k: número máximo de predictores retenidos por la selección anidada.

Cada pipeline comparte los mismos pasos de preprocesamiento:
imputación iterativa con año auxiliar → eliminación de auxiliares →
recorte de binarios a [0, 1] → estandarización → selección L1 (k).
Todos los pasos se ajustan dentro del entrenamiento del pliegue.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from .config import K_PREDICTORES, SEMILLA
from .variables import AUXILIARES, BINARIOS, CONTINUOS

PATRON_CONTINUOS = "^(" + "|".join(CONTINUOS) + ")$"


class EliminarColumnas(BaseEstimator, TransformerMixin):
    """Elimina columnas auxiliares (año) después de imputar."""

    def __init__(self, columnas=tuple(AUXILIARES)):
        self.columnas = columnas

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columnas if c in X.columns])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([c for c in self.feature_names_in_ if c not in self.columnas])


class RecortarBinarias(BaseEstimator, TransformerMixin):
    """Recorta a [0, 1] los binarios imputados por regresión."""

    def __init__(self, columnas=tuple(BINARIOS)):
        self.columnas = columnas

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        cols = [c for c in self.columnas if c in X.columns]
        X[cols] = X[cols].clip(0, 1)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def _preprocesamiento():
    return [
        ("imputar", IterativeImputer(max_iter=10, random_state=SEMILLA, keep_empty_features=True)),
        ("sin_aux", EliminarColumnas()),
        ("recortar", RecortarBinarias()),
        ("escalar", StandardScaler()),
        ("seleccionar", SelectFromModel(
            LogisticRegression(C=0.5, l1_ratio=1.0, solver="saga", max_iter=5000,
                               random_state=SEMILLA),
            max_features=12, threshold=-np.inf)),
    ]


class XGBPonderado(XGBClassifier):
    """XGBoost con scale_pos_weight = negativos/positivos del conjunto de ajuste.

    El peso se recalcula en cada llamada a fit con las etiquetas de ese
    entrenamiento (pliegue interno o externo), de modo que la ponderación del
    análisis S3 no usa información de la cohorte completa.
    """

    def fit(self, X, y, **kwargs):
        y_ = np.asarray(y)
        self.set_params(scale_pos_weight=float((y_ == 0).sum() / max((y_ == 1).sum(), 1)))
        return super().fit(X, y, **kwargs)


def pipeline(nombre: str, ponderar: bool = False) -> Pipeline:
    """Construye el pipeline del modelo `nombre` ∈ {RL, RF, XGB}."""
    pasos = _preprocesamiento()
    if nombre == "RL":
        pasos.append(("spline", ColumnTransformer(
            [("spl", "passthrough", make_column_selector(pattern=PATRON_CONTINUOS))],
            remainder="passthrough", verbose_feature_names_out=False)))
        pasos.append(("modelo", LogisticRegression(
            solver="saga", max_iter=5000, random_state=SEMILLA,
            class_weight="balanced" if ponderar else None)))
    elif nombre == "RF":
        pasos.append(("modelo", RandomForestClassifier(
            n_estimators=500, random_state=SEMILLA, n_jobs=1,
            class_weight="balanced" if ponderar else None)))
    elif nombre == "XGB":
        clase = XGBPonderado if ponderar else XGBClassifier
        pasos.append(("modelo", clase(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_jobs=1, random_state=SEMILLA, verbosity=0)))
    else:
        raise ValueError(nombre)
    return Pipeline(pasos).set_output(transform="pandas")


def espacio(nombre: str) -> dict:
    """Espacio de búsqueda aleatoria preespecificado (SAP §8)."""
    comun = {"seleccionar__max_features": K_PREDICTORES}
    if nombre == "RL":
        return {**comun,
                "modelo__C": loguniform(1e-3, 1e1),
                "modelo__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
                "spline__spl": ["passthrough", SplineTransformer(n_knots=4, degree=3)]}
    if nombre == "RF":
        return {**comun,
                "modelo__max_depth": [3, 5, 8, None],
                "modelo__min_samples_leaf": [5, 10, 20, 40],
                "modelo__max_features": ["sqrt", 0.33, 0.5]}
    if nombre == "XGB":
        return {**comun,
                "modelo__n_estimators": [100, 200, 400, 600],
                "modelo__learning_rate": loguniform(0.01, 0.2),
                "modelo__max_depth": [2, 3, 4],
                "modelo__min_child_weight": [1, 5, 10],
                "modelo__subsample": [0.6, 0.8, 1.0],
                "modelo__colsample_bytree": [0.6, 0.8, 1.0],
                "modelo__reg_lambda": [1, 5, 10],
                "modelo__gamma": [0, 1]}
    raise ValueError(nombre)
