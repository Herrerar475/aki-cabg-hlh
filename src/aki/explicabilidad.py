"""Explicabilidad global y local (SAP §15; OE5).

Nombres:
- SHAP: SHapley Additive exPlanations (Lundberg & Lee, 2017). Se usa en escala
  de probabilidad: TreeExplainer intervencional para RF y XGB (Lundberg et al.,
  2020) y PermutationExplainer para la RL. En ambos casos el fondo son 200
  episodios, pasados como shap.maskers.Independent(fondo, max_samples=200):
  si se pasa una tabla, SHAP la envuelve en Independent con max_samples=100 y
  submuestrea el fondo a 100 filas. El tamaño efectivo se devuelve y se
  registra. El espacio explicado es el de los predictores seleccionados.
- LIME: Local Interpretable Model-agnostic Explanations (Ribeiro et al., 2016),
  con estabilidad medida por el índice de Jaccard entre semillas.
- Z: matriz estandarizada de predictores seleccionados (entrada del modelo).
- U: los mismos predictores imputados en unidades originales (para graficar).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline

from .config import SEMILLA
from .variables import ETIQUETAS, PREDICTORES


def matrices(pipe: Pipeline, X: pd.DataFrame):
    """Devuelve (Z, U, imputada18) para el pipeline final."""
    nombres = [n for n, _ in pipe.steps]
    imputada = pipe[:nombres.index("recortar") + 1].transform(X)      # 18 predictores imputados
    Z = pipe[:nombres.index("seleccionar") + 1].transform(X)          # estandarizados y seleccionados
    U = imputada[list(Z.columns)]
    return Z, U, imputada


def _cola(pipe: Pipeline):
    """Pasos posteriores a la selección (spline opcional + modelo)."""
    i = [n for n, _ in pipe.steps].index("seleccionar")
    return Pipeline(pipe.steps[i + 1:])


def valores_shap(nombre: str, pipe: Pipeline, X: pd.DataFrame, n_fondo=200):
    Z, U, _ = matrices(pipe, X)
    rng = np.random.default_rng(SEMILLA)
    fondo = Z.iloc[rng.choice(len(Z), size=min(n_fondo, len(Z)), replace=False)]
    masker = shap.maskers.Independent(fondo, max_samples=n_fondo)
    if nombre in ("RF", "XGB"):
        exp = shap.TreeExplainer(pipe.named_steps["modelo"], data=masker,
                                 feature_perturbation="interventional", model_output="probability")
        n_efectivo = int(np.asarray(exp.data).shape[0])
        sv = exp.shap_values(Z, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        base = exp.expected_value
        base = float(np.atleast_1d(base)[-1])
    else:
        cola = _cola(pipe)
        f = lambda A: cola.predict_proba(pd.DataFrame(A, columns=Z.columns))[:, 1]  # noqa: E731
        exp = shap.PermutationExplainer(f, masker, seed=SEMILLA)
        n_efectivo = int(np.asarray(masker.data).shape[0])
        res = exp(Z.to_numpy(), max_evals=2 * Z.shape[1] + 1 + 200, silent=True)
        sv, base = res.values, float(np.mean(res.base_values))
    valores_shap.fondo_efectivo = n_efectivo
    return pd.DataFrame(sv, columns=Z.columns, index=Z.index), base, Z, U


def importancia(sv: pd.DataFrame) -> pd.Series:
    return sv.abs().mean().sort_values(ascending=False)


def lime_estabilidad(nombre: str, pipe: Pipeline, X: pd.DataFrame, casos: dict,
                     semillas=range(10), n_rasgos=5):
    """Explicaciones LIME por caso y estabilidad (Jaccard medio entre semillas)."""
    _, _, imputada = matrices(pipe, X)
    i = [n for n, _ in pipe.steps].index("recortar")
    resto = Pipeline(pipe.steps[i:])
    f = lambda A: resto.predict_proba(pd.DataFrame(A, columns=PREDICTORES))  # noqa: E731
    filas, estab = [], []
    for etiqueta, idx in casos.items():
        conjuntos = []
        for s in semillas:
            exp = LimeTabularExplainer(imputada.to_numpy(), feature_names=PREDICTORES,
                                       class_names=["no", "aki"], discretize_continuous=True,
                                       mode="classification", random_state=s)
            e = exp.explain_instance(imputada.loc[idx].to_numpy(), f, num_features=n_rasgos,
                                     num_samples=5000)
            lista = e.as_list()
            conjuntos.append({_variable(r) for r, _ in lista})
            if s == 0:
                for regla, peso in lista:
                    filas.append({"caso": etiqueta, "indice": idx, "regla": regla, "peso": peso,
                                  "variable": _variable(regla)})
        jacc = [len(a & b) / len(a | b) for a, b in itertools.combinations(conjuntos, 2)]
        estab.append({"caso": etiqueta, "indice": idx, "jaccard_medio": float(np.mean(jacc)),
                      "jaccard_min": float(np.min(jacc))})
    return pd.DataFrame(filas), pd.DataFrame(estab)


def _variable(regla: str) -> str:
    for v in sorted(PREDICTORES, key=len, reverse=True):
        if v in regla:
            return v
    return regla


def etiqueta(v):
    return ETIQUETAS.get(v, v)
